// Paged attention, v1: decode-only, one thread block per (head, sequence).
//
// Reads K and V *in place* through the block table. Nothing is gathered into a
// scratch buffer, which is the entire difference from the Python oracle in
// pagedserve/attention/gather.py and the reason this file exists.
//
// v1 is the "correct and slow" kernel the roadmap asks for, written to be
// read and diffed against the oracle rather than to be fast:
//
// - blockDim.x is head_dim rounded up to a power of two. Thread `d` owns
//   query[d] and the output accumulator acc[d] for the whole sequence.
// - Tokens are walked in order. Each token's score q.k is a shared-memory tree
//   reduction across the threads of the block.
// - Softmax is online (Milkovich & Gimelshein; FlashAttention): a running max
//   `m` and normaliser `l` are kept and the accumulator is rescaled whenever
//   the max grows, so the scores are never materialised and the kernel is a
//   single pass over the KV.
// - Accumulation is fp32 regardless of the storage dtype.
// - Grouped-query attention is handled by index arithmetic: query head `h`
//   reads KV head `h / (num_heads / num_kv_heads)`. K/V are never repeated.
//
// v1 is kept, unchanged and selectable (EngineConfig.paged_attention_kernel),
// as the kernel-level control for v2 below.
//
// ---------------------------------------------------------------------------
// v2: the same contract, built around what made v1 slow.
//
// v1 is latency-bound, not bandwidth-bound. Each block walks its sequence one
// token at a time, and every token costs a 7-level shared-memory reduction with
// a __syncthreads per level: a serial chain of ~2k dependent steps for a
// 2048-token context, run by only num_heads x num_seqs blocks. At batch 1 that
// is 14 blocks on an 84-SM card. v2 changes three things, in order of impact:
//
// 1. Split-K across thread blocks (flash-decoding). When num_heads x num_seqs
//    blocks would leave the machine idle, the context is cut into 512-token
//    partitions, one block each, and a second tiny kernel merges the partial
//    softmaxes. The serial chain shrinks by the number of partitions and the
//    grid grows by the same factor.
// 2. Many tokens in flight per block. A token's head_dim is covered by
//    head_dim / VEC threads (8 for head_dim 64 in fp16), so a 128-thread block
//    scores 16 tokens at once, and the q.k reduction is a 3-step register
//    shuffle (__shfl_xor_sync) inside that thread group -- no shared memory and
//    no block barrier per token.
// 3. 16-byte loads. Each thread reads its K and V slice as one uint4, so a
//    token group reads one contiguous head_dim row in a single transaction.
//
// Softmax is two-level: within a partition the scores are held in shared memory
// (exact max, then exponentials, then the V pass); across partitions the usual
// online rescale is applied, in-block when the block owns several partitions
// and in the merge kernel when the partitions were split across blocks.
//
// Shapes v2 does not specialise (head_dim other than 64/128/256 for 16-bit
// types or 64/128 for fp32, float64, misaligned caches) fall back to v1, so the
// op is total over every input v1 accepts.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kMaxHeadDim = 256;

int next_power_of_two(int value) {
  int result = 32;  // never below a warp
  while (result < value) result <<= 1;
  return result;
}

template <typename scalar_t>
__global__ void paged_attention_v1_kernel(
    scalar_t* __restrict__ out,                // [num_seqs, num_heads, head_dim]
    const scalar_t* __restrict__ query,        // [num_seqs, num_heads, head_dim] (strided)
    const scalar_t* __restrict__ key_cache,    // [num_blocks, block_size, num_kv_heads, head_dim]
    const scalar_t* __restrict__ value_cache,  // same layout as key_cache
    const int64_t* __restrict__ block_tables,  // [num_seqs, max_blocks]
    const int32_t* __restrict__ seq_lens,      // [num_seqs]
    const int num_kv_heads, const int head_dim, const int block_size, const int max_blocks,
    const int64_t q_stride_seq, const int64_t q_stride_head, const float scale) {
  extern __shared__ float reduce_buf[];  // blockDim.x floats

  const int head = blockIdx.x;
  const int seq = blockIdx.y;
  const int num_heads = gridDim.x;
  const int d = threadIdx.x;
  const bool active = d < head_dim;

  const int kv_head = head / (num_heads / num_kv_heads);
  // Never read past the table: a seq_len longer than the table is a caller bug,
  // and clamping makes it the reference's behaviour rather than a wild read.
  const int seq_len = min(seq_lens[seq], max_blocks * block_size);
  const int64_t* table = block_tables + static_cast<int64_t>(seq) * max_blocks;

  const int64_t token_stride = static_cast<int64_t>(num_kv_heads) * head_dim;
  const int64_t block_stride = static_cast<int64_t>(block_size) * token_stride;
  const int64_t head_offset = static_cast<int64_t>(kv_head) * head_dim + d;

  // Fold the softmax scale into q once rather than into every score.
  const float q = active
                      ? static_cast<float>(query[seq * q_stride_seq + head * q_stride_head + d]) *
                            scale
                      : 0.0f;

  float running_max = -INFINITY;
  float running_sum = 0.0f;
  float acc = 0.0f;

  for (int t = 0; t < seq_len; ++t) {
    const int64_t block = table[t / block_size];
    const int64_t offset = block * block_stride + (t % block_size) * token_stride + head_offset;

    reduce_buf[d] = active ? q * static_cast<float>(key_cache[offset]) : 0.0f;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (d < stride) reduce_buf[d] += reduce_buf[d + stride];
      __syncthreads();
    }
    const float score = reduce_buf[0];
    // Every thread must read the score before the next token overwrites it.
    __syncthreads();

    const float new_max = fmaxf(running_max, score);
    // exp(-inf) == 0, so the first token needs no special case.
    const float correction = expf(running_max - new_max);
    const float p = expf(score - new_max);
    const float v = active ? static_cast<float>(value_cache[offset]) : 0.0f;
    running_sum = running_sum * correction + p;
    acc = acc * correction + p * v;
    running_max = new_max;
  }

  if (active) {
    const float result = running_sum > 0.0f ? acc / running_sum : 0.0f;
    out[(static_cast<int64_t>(seq) * num_heads + head) * head_dim + d] =
        static_cast<scalar_t>(result);
  }
}

}  // namespace

namespace {

// Argument validation shared by v1 and v2: the two kernels accept exactly the
// same inputs, which is what makes v1 a valid fallback for v2.
void check_paged_attention_args(const torch::Tensor& query, const torch::Tensor& key_cache,
                                const torch::Tensor& value_cache,
                                const torch::Tensor& block_tables,
                                const torch::Tensor& seq_lens) {
  TORCH_CHECK(query.is_cuda(), "query must be a CUDA tensor");
  TORCH_CHECK(key_cache.is_cuda() && value_cache.is_cuda(), "KV cache must be on CUDA");
  TORCH_CHECK(block_tables.is_cuda() && seq_lens.is_cuda(),
              "block_tables and seq_lens must be on CUDA");
  TORCH_CHECK(query.dim() == 3, "query must be [num_seqs, num_heads, head_dim]");
  TORCH_CHECK(key_cache.dim() == 4,
              "key_cache must be [num_blocks, block_size, num_kv_heads, head_dim]");
  TORCH_CHECK(key_cache.sizes() == value_cache.sizes(), "K and V caches differ in shape");
  TORCH_CHECK(key_cache.is_contiguous() && value_cache.is_contiguous(),
              "KV cache must be contiguous");
  TORCH_CHECK(query.scalar_type() == key_cache.scalar_type() &&
                  query.scalar_type() == value_cache.scalar_type(),
              "query and KV cache dtypes differ");
  TORCH_CHECK(query.stride(2) == 1, "query's last dimension must be contiguous");
  TORCH_CHECK(block_tables.scalar_type() == torch::kInt64 && block_tables.dim() == 2,
              "block_tables must be a 2-D int64 tensor");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32 && seq_lens.dim() == 1,
              "seq_lens must be a 1-D int32 tensor");

  const int64_t num_seqs = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_kv_heads = key_cache.size(2);

  TORCH_CHECK(key_cache.size(3) == head_dim, "query and cache head_dim differ");
  TORCH_CHECK(head_dim <= kMaxHeadDim, "head_dim above ", kMaxHeadDim, " is not supported");
  TORCH_CHECK(num_kv_heads > 0 && num_heads % num_kv_heads == 0,
              "num_heads must be a multiple of num_kv_heads");
  TORCH_CHECK(block_tables.size(0) == num_seqs && seq_lens.size(0) == num_seqs,
              "block_tables / seq_lens batch size does not match query");
}

}  // namespace

torch::Tensor paged_attention_v1(torch::Tensor query, torch::Tensor key_cache,
                                 torch::Tensor value_cache, torch::Tensor block_tables,
                                 torch::Tensor seq_lens, double scale) {
  check_paged_attention_args(query, key_cache, value_cache, block_tables, seq_lens);

  const int num_seqs = static_cast<int>(query.size(0));
  const int num_heads = static_cast<int>(query.size(1));
  const int head_dim = static_cast<int>(query.size(2));
  const int block_size = static_cast<int>(key_cache.size(1));
  const int num_kv_heads = static_cast<int>(key_cache.size(2));

  auto out = torch::empty({num_seqs, num_heads, head_dim}, query.options());
  if (num_seqs == 0) return out;

  auto tables = block_tables.contiguous();
  auto lens = seq_lens.contiguous();

  const at::cuda::OptionalCUDAGuard guard(device_of(query));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int threads = next_power_of_two(head_dim);
  const dim3 grid(num_heads, num_seqs);
  const size_t shared_bytes = threads * sizeof(float);

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, query.scalar_type(), "paged_attention_v1",
      [&] {
        paged_attention_v1_kernel<scalar_t><<<grid, threads, shared_bytes, stream>>>(
            out.data_ptr<scalar_t>(), query.data_ptr<scalar_t>(), key_cache.data_ptr<scalar_t>(),
            value_cache.data_ptr<scalar_t>(), tables.data_ptr<int64_t>(),
            lens.data_ptr<int32_t>(), num_kv_heads, head_dim, block_size,
            static_cast<int>(tables.size(1)), query.stride(0), query.stride(1),
            static_cast<float>(scale));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ===========================================================================
// v2
// ===========================================================================

namespace {

constexpr int kV2Threads = 128;
constexpr int kV2Warps = kV2Threads / 32;
// 512 tokens of fp32 scores is 2 KB of shared memory, and 512 is long enough
// that the merge kernel's cost is noise next to the partition's KV traffic.
constexpr int kV2PartitionSize = 512;
// Split the context across blocks only while the unsplit grid would leave the
// card under-filled. Measured in blocks per SM; 4 keeps several resident.
constexpr int kV2MinBlocksPerSm = 4;

__device__ __forceinline__ float warp_reduce_max(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  }
  return value;
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

// Block-wide reductions; every thread gets the result. `scratch` holds one
// float per warp. Both end on a barrier, so `scratch` is free again on return
// and every shared-memory write made before the call is visible after it.
__device__ __forceinline__ float block_reduce_max(float value, float* scratch) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  value = warp_reduce_max(value);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  value = lane < kV2Warps ? scratch[lane] : -INFINITY;
  value = warp_reduce_max(value);
  __syncthreads();
  return value;
}

__device__ __forceinline__ float block_reduce_sum(float value, float* scratch) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  value = warp_reduce_sum(value);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  value = lane < kV2Warps ? scratch[lane] : 0.0f;
  value = warp_reduce_sum(value);
  __syncthreads();
  return value;
}

// One 16-byte load, widened to fp32. `ptr` must be 16-byte aligned; the host
// side checks the cache base, and every offset below is a multiple of VEC.
template <typename scalar_t, int VEC>
__device__ __forceinline__ void load_vec(const scalar_t* __restrict__ ptr, float (&dst)[VEC]) {
  static_assert(VEC * sizeof(scalar_t) == 16, "a vector is one 16-byte load");
  alignas(16) scalar_t raw[VEC];
  *reinterpret_cast<uint4*>(raw) = __ldg(reinterpret_cast<const uint4*>(ptr));
#pragma unroll
  for (int i = 0; i < VEC; ++i) dst[i] = static_cast<float>(raw[i]);
}

// Grid: (num_heads, num_seqs, num_splits). Block: kV2Threads.
//
// Thread layout: TPT = HEAD_DIM / VEC threads cover one token's head_dim, VEC
// elements each. TPT divides 32, so a token group never straddles a warp and
// the q.k reduction is a TPT-wide xor shuffle. A block processes
// kV2Threads / TPT tokens per pass.
//
// Block `split` owns partitions split, split + num_splits, ... of its
// sequence. With num_splits == 1 that is all of them, and the result is final;
// otherwise it is one partition, and the partial (normalised output, max, sum)
// goes to the merge kernel.
template <typename scalar_t, int HEAD_DIM>
__global__ void __launch_bounds__(kV2Threads) paged_attention_v2_kernel(
    scalar_t* __restrict__ out,                // [num_seqs, num_heads, HEAD_DIM]
    float* __restrict__ partial_out,           // [num_seqs, num_heads, num_splits, HEAD_DIM]
    float* __restrict__ partial_max,           // [num_seqs, num_heads, num_splits]
    float* __restrict__ partial_sum,           // [num_seqs, num_heads, num_splits]
    const scalar_t* __restrict__ query,        // [num_seqs, num_heads, HEAD_DIM] (strided)
    const scalar_t* __restrict__ key_cache,    // [num_blocks, block_size, num_kv_heads, HEAD_DIM]
    const scalar_t* __restrict__ value_cache,  // same layout as key_cache
    const int64_t* __restrict__ block_tables,  // [num_seqs, max_blocks]
    const int32_t* __restrict__ seq_lens,      // [num_seqs]
    const int num_kv_heads, const int block_size, const int max_blocks,
    const int64_t q_stride_seq, const int64_t q_stride_head, const float scale) {
  constexpr int VEC = 16 / static_cast<int>(sizeof(scalar_t));
  constexpr int TPT = HEAD_DIM / VEC;
  constexpr int TOKENS_PER_PASS = kV2Threads / TPT;
  static_assert(HEAD_DIM % VEC == 0, "head_dim must be a whole number of vectors");
  static_assert(TPT <= 32 && (TPT & (TPT - 1)) == 0, "a token group must tile a warp");

  __shared__ float scores[kV2PartitionSize];
  __shared__ float reduce_scratch[kV2Warps];
  __shared__ float out_scratch[kV2Warps][HEAD_DIM];

  const int head = blockIdx.x;
  const int seq = blockIdx.y;
  const int split = blockIdx.z;
  const int num_heads = gridDim.x;
  const int num_splits = gridDim.z;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int group_lane = tid % TPT;   // which VEC-wide slice of head_dim
  const int token_slot = tid / TPT;   // which token of a pass

  const int kv_head = head / (num_heads / num_kv_heads);
  const int seq_len = min(seq_lens[seq], max_blocks * block_size);
  const int64_t* table = block_tables + static_cast<int64_t>(seq) * max_blocks;
  const int64_t token_stride = static_cast<int64_t>(num_kv_heads) * HEAD_DIM;
  const int64_t block_stride = static_cast<int64_t>(block_size) * token_stride;
  const int64_t lane_offset = static_cast<int64_t>(kv_head) * HEAD_DIM + group_lane * VEC;

  // q is read once per block, through its strides (it is usually a view of
  // the QKV projection), with the softmax scale folded in.
  float q[VEC];
  const scalar_t* q_ptr = query + seq * q_stride_seq + head * q_stride_head + group_lane * VEC;
#pragma unroll
  for (int i = 0; i < VEC; ++i) q[i] = static_cast<float>(q_ptr[i]) * scale;

  float acc[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) acc[i] = 0.0f;
  // Block-uniform: both come out of block reductions.
  float running_max = -INFINITY;
  float running_sum = 0.0f;

  for (int start = split * kV2PartitionSize; start < seq_len;
       start += num_splits * kV2PartitionSize) {
    const int count = min(kV2PartitionSize, seq_len - start);

    // Pass 1: scores. The trip count is uniform across the block, so every
    // lane reaches the full-mask shuffle; lanes past `count` contribute 0 and
    // write nothing.
    float local_max = -INFINITY;
    for (int base = 0; base < count; base += TOKENS_PER_PASS) {
      const int i = base + token_slot;
      const bool valid = i < count;
      float dot = 0.0f;
      if (valid) {
        const int t = start + i;
        float k[VEC];
        load_vec<scalar_t, VEC>(
            key_cache + table[t / block_size] * block_stride + (t % block_size) * token_stride +
                lane_offset,
            k);
#pragma unroll
        for (int j = 0; j < VEC; ++j) dot += q[j] * k[j];
      }
#pragma unroll
      for (int offset = TPT / 2; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, offset);
      }
      if (valid) {
        if (group_lane == 0) scores[i] = dot;
        local_max = fmaxf(local_max, dot);
      }
    }
    const float new_max = fmaxf(running_max, block_reduce_max(local_max, reduce_scratch));

    // Pass 2: exponentials, in place. exp(-inf) == 0 covers the first partition.
    float local_sum = 0.0f;
    for (int i = tid; i < count; i += kV2Threads) {
      const float p = expf(scores[i] - new_max);
      scores[i] = p;
      local_sum += p;
    }
    const float correction = expf(running_max - new_max);
    running_sum = running_sum * correction + block_reduce_sum(local_sum, reduce_scratch);
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] *= correction;

    // Pass 3: probability-weighted V. No shuffles, so no uniformity needed.
    for (int i = token_slot; i < count; i += TOKENS_PER_PASS) {
      const int t = start + i;
      float v[VEC];
      load_vec<scalar_t, VEC>(
          value_cache + table[t / block_size] * block_stride + (t % block_size) * token_stride +
              lane_offset,
          v);
      const float p = scores[i];
#pragma unroll
      for (int j = 0; j < VEC; ++j) acc[j] += p * v[j];
    }
    running_max = new_max;
    // The next partition overwrites `scores`.
    __syncthreads();
  }

  // Each thread holds a partial sum over its own tokens. Fold the token groups
  // of a warp together (same group_lane, lanes TPT apart), then the warps.
#pragma unroll
  for (int j = 0; j < VEC; ++j) {
#pragma unroll
    for (int offset = TPT; offset < 32; offset <<= 1) {
      acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], offset);
    }
  }
  if (lane < TPT) {
#pragma unroll
    for (int j = 0; j < VEC; ++j) out_scratch[warp][lane * VEC + j] = acc[j];
  }
  __syncthreads();

  const float inv_sum = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
  const int64_t row = static_cast<int64_t>(seq) * num_heads + head;
  for (int d = tid; d < HEAD_DIM; d += kV2Threads) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kV2Warps; ++w) total += out_scratch[w][d];
    if (num_splits == 1) {
      out[row * HEAD_DIM + d] = static_cast<scalar_t>(total * inv_sum);
    } else {
      partial_out[(row * num_splits + split) * HEAD_DIM + d] = total * inv_sum;
    }
  }
  if (num_splits > 1 && tid == 0) {
    partial_max[row * num_splits + split] = running_max;
    partial_sum[row * num_splits + split] = running_sum;
  }
}

// Grid: (num_heads, num_seqs). Merges the partitions of one (head, sequence).
// A split that owned no tokens has sum 0 and is skipped, which also keeps its
// -inf max out of the arithmetic; a sequence with no tokens at all yields 0,
// as v1 does.
template <typename scalar_t>
__global__ void paged_attention_v2_merge_kernel(scalar_t* __restrict__ out,
                                                const float* __restrict__ partial_out,
                                                const float* __restrict__ partial_max,
                                                const float* __restrict__ partial_sum,
                                                const int head_dim, const int num_splits) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  const float* maxes = partial_max + row * num_splits;
  const float* sums = partial_sum + row * num_splits;

  float global_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    if (sums[s] > 0.0f) global_max = fmaxf(global_max, maxes[s]);
  }
  float denom = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    if (sums[s] > 0.0f) denom += sums[s] * expf(maxes[s] - global_max);
  }
  const float inv_denom = denom > 0.0f ? 1.0f / denom : 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float numer = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      if (sums[s] > 0.0f) {
        // partial_out is already normalised by its own sum, so the weight is
        // the partition's share of the global softmax mass.
        numer += partial_out[(row * num_splits + s) * head_dim + d] * sums[s] *
                 expf(maxes[s] - global_max);
      }
    }
    out[row * head_dim + d] = static_cast<scalar_t>(numer * inv_denom);
  }
}

template <typename scalar_t, int HEAD_DIM>
void launch_paged_attention_v2(torch::Tensor& out, const torch::Tensor& query,
                               const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                               const torch::Tensor& tables, const torch::Tensor& lens,
                               int num_splits, float scale, cudaStream_t stream) {
  const int num_seqs = static_cast<int>(query.size(0));
  const int num_heads = static_cast<int>(query.size(1));
  const int block_size = static_cast<int>(key_cache.size(1));
  const int num_kv_heads = static_cast<int>(key_cache.size(2));
  const int max_blocks = static_cast<int>(tables.size(1));

  torch::Tensor partial_out, partial_max, partial_sum;
  float* partial_out_ptr = nullptr;
  float* partial_max_ptr = nullptr;
  float* partial_sum_ptr = nullptr;
  if (num_splits > 1) {
    // Allocated per call from the caching allocator; under CUDA-graph capture
    // these come from the graph's private pool, at fixed addresses.
    const auto f32 = query.options().dtype(torch::kFloat32);
    partial_out = torch::empty({num_seqs, num_heads, num_splits, HEAD_DIM}, f32);
    partial_max = torch::empty({num_seqs, num_heads, num_splits}, f32);
    partial_sum = torch::empty({num_seqs, num_heads, num_splits}, f32);
    partial_out_ptr = partial_out.data_ptr<float>();
    partial_max_ptr = partial_max.data_ptr<float>();
    partial_sum_ptr = partial_sum.data_ptr<float>();
  }

  const dim3 grid(num_heads, num_seqs, num_splits);
  paged_attention_v2_kernel<scalar_t, HEAD_DIM><<<grid, kV2Threads, 0, stream>>>(
      out.data_ptr<scalar_t>(), partial_out_ptr, partial_max_ptr, partial_sum_ptr,
      query.data_ptr<scalar_t>(), key_cache.data_ptr<scalar_t>(),
      value_cache.data_ptr<scalar_t>(), tables.data_ptr<int64_t>(), lens.data_ptr<int32_t>(),
      num_kv_heads, block_size, max_blocks, query.stride(0), query.stride(1), scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (num_splits > 1) {
    const dim3 merge_grid(num_heads, num_seqs);
    paged_attention_v2_merge_kernel<scalar_t><<<merge_grid, kV2Threads, 0, stream>>>(
        out.data_ptr<scalar_t>(), partial_out_ptr, partial_max_ptr, partial_sum_ptr, HEAD_DIM,
        num_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Whether v2 has a specialisation for this input; otherwise v1 runs.
bool v2_supports(const torch::Tensor& query, const torch::Tensor& key_cache,
                 const torch::Tensor& value_cache) {
  const auto dtype = query.scalar_type();
  const int64_t head_dim = query.size(2);
  const bool sixteen_bit = dtype == at::ScalarType::Half || dtype == at::ScalarType::BFloat16;
  const bool fp32 = dtype == at::ScalarType::Float;
  const bool shape_ok = (sixteen_bit && (head_dim == 64 || head_dim == 128 || head_dim == 256)) ||
                        (fp32 && (head_dim == 64 || head_dim == 128));
  const auto aligned = [](const torch::Tensor& t) {
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  return shape_ok && aligned(key_cache) && aligned(value_cache);
}

// Split only when the unsplit grid under-fills the card, and then into as
// many partitions as the longest possible context needs. Decided from shapes
// alone -- never from seq_lens, which live on the device -- so it costs no host
// sync and a captured CUDA graph always takes the same path.
int v2_num_splits(int num_seqs, int num_heads, int max_blocks, int block_size) {
  const int64_t max_context = static_cast<int64_t>(max_blocks) * block_size;
  const int num_partitions =
      static_cast<int>((max_context + kV2PartitionSize - 1) / kV2PartitionSize);
  if (num_partitions <= 1) return 1;
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t blocks = static_cast<int64_t>(num_seqs) * num_heads;
  return blocks < static_cast<int64_t>(kV2MinBlocksPerSm) * sms ? num_partitions : 1;
}

}  // namespace

torch::Tensor paged_attention_v2(torch::Tensor query, torch::Tensor key_cache,
                                 torch::Tensor value_cache, torch::Tensor block_tables,
                                 torch::Tensor seq_lens, double scale) {
  check_paged_attention_args(query, key_cache, value_cache, block_tables, seq_lens);
  if (!v2_supports(query, key_cache, value_cache)) {
    return paged_attention_v1(query, key_cache, value_cache, block_tables, seq_lens, scale);
  }

  const int num_seqs = static_cast<int>(query.size(0));
  const int num_heads = static_cast<int>(query.size(1));
  const int head_dim = static_cast<int>(query.size(2));
  auto out = torch::empty({num_seqs, num_heads, head_dim}, query.options());
  if (num_seqs == 0) return out;

  auto tables = block_tables.contiguous();
  auto lens = seq_lens.contiguous();
  const at::cuda::OptionalCUDAGuard guard(device_of(query));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int num_splits = v2_num_splits(num_seqs, num_heads, static_cast<int>(tables.size(1)),
                                       static_cast<int>(key_cache.size(1)));
  const float fscale = static_cast<float>(scale);

#define PAGEDSERVE_V2_HEAD_DIM(SCALAR, DIM)                                                  \
  case DIM:                                                                                  \
    launch_paged_attention_v2<SCALAR, DIM>(out, query, key_cache, value_cache, tables, lens, \
                                           num_splits, fscale, stream);                      \
    break;

  switch (query.scalar_type()) {
    case at::ScalarType::Half:
      switch (head_dim) {
        PAGEDSERVE_V2_HEAD_DIM(at::Half, 64)
        PAGEDSERVE_V2_HEAD_DIM(at::Half, 128)
        PAGEDSERVE_V2_HEAD_DIM(at::Half, 256)
        default: TORCH_CHECK(false, "unreachable: v2_supports admitted head_dim ", head_dim);
      }
      break;
    case at::ScalarType::BFloat16:
      switch (head_dim) {
        PAGEDSERVE_V2_HEAD_DIM(at::BFloat16, 64)
        PAGEDSERVE_V2_HEAD_DIM(at::BFloat16, 128)
        PAGEDSERVE_V2_HEAD_DIM(at::BFloat16, 256)
        default: TORCH_CHECK(false, "unreachable: v2_supports admitted head_dim ", head_dim);
      }
      break;
    case at::ScalarType::Float:
      switch (head_dim) {
        PAGEDSERVE_V2_HEAD_DIM(float, 64)
        PAGEDSERVE_V2_HEAD_DIM(float, 128)
        default: TORCH_CHECK(false, "unreachable: v2_supports admitted head_dim ", head_dim);
      }
      break;
    default:
      TORCH_CHECK(false, "unreachable: v2_supports admitted dtype ", query.scalar_type());
  }
#undef PAGEDSERVE_V2_HEAD_DIM
  return out;
}

// For tests and the microbenchmark: how v2 would split this shape on the
// current device. 1 means a single pass per (head, sequence) and no merge.
int64_t paged_attention_v2_num_splits(int64_t num_seqs, int64_t num_heads, int64_t max_blocks,
                                      int64_t block_size) {
  return v2_num_splits(static_cast<int>(num_seqs), static_cast<int>(num_heads),
                       static_cast<int>(max_blocks), static_cast<int>(block_size));
}
