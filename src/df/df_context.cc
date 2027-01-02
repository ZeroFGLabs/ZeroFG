// ReallyZero (Mode::kReallyZero), the dense flow: RC5 seed 2 from the ZeroFG laboratory, the Eco form of its `df` profile
// (testbed/src/core/df_runner.cc on the algorithm repository), written from the published algorithms (DIS, Kroeger et al. 2016; the Super SloMo
// midpoint flow) and the laboratory's own cleanup:
//
//   down    the luma pyramid of A and B (level 1 straight from the Reals, the coarser levels from the level above), R16F textures
//   up      the starting flow of a level, both directions: twice the coarser level's flow
//   patch   the DIS inverse search, 8 x 8 patches every 4 px, two Gauss-Newton steps, both directions in one dispatch: eight patches per
//           64-wide wave (8 lanes each, shuffle sums) where the device shuffles (the Adreno pays a fixed cost per wave), one 64-wide
//           subgroup per patch where it only adds, the workgroup form otherwise (Compat)
//   dense   the densification: each pixel the residual-weighted mean of the patches covering it
//   final   the middle picture from the midpoint flow (the Reals through the clamped five-tap Catmull-Rom kernel), and the doubt indicator
//   clean   the doubt density over 9 x 9 and the 5 x 5 blend where it rises, into the output
//
// The flow is solved down to half resolution. Optional starts retain last pair's flow; optional pyramid retention uses Image::sequence to identify the same Real. Any phase in (0, 1): the
// middle is the product's own final pass, any other phase its phase form (MFG), and another phase of the pair just recorded records only the
// picture (SetPairRepeat / SetPicturePhase).

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifdef ZFG_DF_PROFILE
#include <cstdio>
#endif
#include <memory>
#include <vector>

#include "algorithm.h"
#include "vulkan_buffer.h"
#include "vulkan_dispatch.h"
#include "vulkan_image.h"

#include "df_clean_t.h"
#include "df_clist.h"
#include "df_halo.h"
#ifdef ZFG_DF_ALT_PASS
#include "df_alt.h"
#ifndef ZFG_DF_ALT_STEP
#define ZFG_DF_ALT_STEP 1
#endif
#endif
#include "df_cam.h"
#include "df_cut.h"
#include "df_dense.h"
#include "df_down.h"
#include "df_final.h"
#include "df_final_phase.h"
#ifdef ZFG_DF_DIRECT_RGBA8
#include "df_final_rgba8.h"
#include "df_final_phase_rgba8.h"
#include "df_final_r_rgba8.h"
#include "df_final_phase_r_rgba8.h"
#include "df_final_r_nw_rgba8.h"
#include "df_final_all_r_rgba8.h"
#include "df_clean_t_rgba8.h"
#include "df_clean_r_rgba8.h"
#endif
#include "df_patch_q.h"
#include "df_patch_q8.h"
#include "df_patch_sg.h"
#include "df_patch_wg.h"
#include "df_up.h"
#include "df_cam_r.h"
#include "df_clean_r.h"
#include "df_clist_r.h"
#include "df_dense_r.h"
#include "df_ends.h"
#include "df_fill.h"
#include "df_final_all_r.h"
#include "df_final_phase_r.h"
#include "df_final_r.h"
#include "df_final_r_nw.h"
#include "df_fine.h"
#include "df_fine_nw.h"
#include "df_patch_r.h"
#include "df_patch_r_nw.h"
#include "df_vote.h"
#include "rc3_crop.h"

namespace zerofg {
namespace {

// The laboratory's Eco defaults (2026-10-28).
constexpr int32_t kPatch = 8, kStride = 4, kIterations = 2;
// RZ+ (2026-11-20): four Gauss-Newton steps for the product (Zero's base keeps two). The 60 fps set (Spider-Man 2, Uncharted 4, Forza 5,
// three Arkham Knight clips) gained +0.01 to +0.09 dB with no pair lost; the raycaster's rolling ball +0.8. The search stops when it converges,
// so the S20's patch search went from 1.20 to 1.25 ms.
constexpr int32_t kProductIterations = 4;
constexpr uint32_t kFinest = 1;                    // the flow is solved down to level 1 (half resolution)
constexpr size_t kMaxLevels = 16;                  // 16384 px halves to the 24 px floor in 10 levels
constexpr float kDisagreement = 35.0f;             // luma (0..255) the two warps may disagree by before a pixel is doubtful
constexpr float kLoop = 1.0f;                      // px the forward-backward loop may miss by
constexpr float kCleanLow = 0.30f, kCleanHigh = 0.70f;  // the doubt density ramp of the blend
// Zero's base (the dense source, not the product): its cleanup. In the lab (extclean=0, 2026-11-17) the quality was the same to two
// decimals on five clips and the 840's Turnip spent 0.38 ms less per pair at a low clock, but only about 0.05 ms at the clock a game holds;
// in the core the moving pairs of an Arkham slice lose 0.07 dB without it. Kept on (1, 1.1's base); 0 records neither the tile list nor the
// cleanup.
#ifndef ZFG_RC7_BASE_CLEAN
#define ZFG_RC7_BASE_CLEAN 1
#endif
constexpr bool kBaseClean = ZFG_RC7_BASE_CLEAN != 0;
// HUD S.H.I.E.L.D. (Synthetic-trained Hold Inference with Explicit Learned Decisions; the RZ+ HUD rule of 2026-12-08,
// shaders/df/df_hudrule.comp): a fixed logistic rule per 4 x 4 cell, found with the HUD net as an instrument and fitted only on the
// raycaster's random suites, that blends the plain mean of the Reals over the picture where the screen agrees in place. Built in, on by
// default since the owner's in-game verdict (2026-12-09, DroidDeck: the button that the pan mangled comes out whole and never travels);
// 0 is the lab's way back to the old per-pixel hold. It comes first (the owner, 2026-12-08: the HUD hold before the motion): its cells
// from the Reals before the search, and with ZFG_DF_HUD_EXCLUDE (default on with the rule) the patch search and the camera's vote leave
// out what it will hold.
#ifndef ZFG_DF_HUD_RULE
#define ZFG_DF_HUD_RULE 1
#endif
constexpr bool kHudRule = ZFG_DF_HUD_RULE != 0;
#ifndef ZFG_DF_HUD_EXCLUDE
#define ZFG_DF_HUD_EXCLUDE 0
#endif
constexpr bool kHudExclude = ZFG_DF_HUD_EXCLUDE != 0;
// With the exclusion, the held pixels are a layer that stands still: their finest vectors go to zero (ZFG_DF_HUD_ZERO, default on).
#ifndef ZFG_DF_HUD_ZERO
#define ZFG_DF_HUD_ZERO 1
#endif
constexpr bool kHudZero = ZFG_DF_HUD_ZERO != 0;
// Cost diagnosis only: ZFG_DF_HUD_APPLY=0 computes the cells but does not blend.
#ifndef ZFG_DF_HUD_APPLY
#define ZFG_DF_HUD_APPLY 1
#endif
constexpr bool kHudApply = ZFG_DF_HUD_APPLY != 0;
// The rule's diet (2026-12-08, S20 FE a1s, off 7.51 ms a pair): ZFG_DF_HUD_EVERY=N updates the cells every N pairs, their runs advancing N
// at a time; the blend's per-pixel gate on |A - B| still guards what changed in between (2: -0.31 ms, HUD gain equal or a hair better on
// five clips; 4, the default: -0.45 ms, the same again: Arkham 2 HUD +0.500, Arkham 1 +0.972, Katamari +0.101, GoW whole +0.079).
// ZFG_DF_HUD_REPLACE=1: the rule stands in for RZ+'s per-pixel hold (DF_PRODUCT_OPTS 64: -0.13 ms, the same gain; the rule
// covers it). Both on: the rule +0.40 ms instead of +0.99. The motion repair has no cells (HudCells()): its vote finds what stands still
// on the screen from the letters up (df_vote.comp), every pair, for 3 to 8 % of the pair's time less on the Adreno 840 and a cleaner picture. Tried and dropped: the nearest cell (no gain), the blend into the compact
// words for the cleanup (-0.30 ms but half the HUD gain: the HUD sits in doubt, and the cleanup smears what the blend held), skipping the
// cleanup's blend per tile (+0.9 ms on Turnip), the cells reduced by subgroup shuffles instead of shared memory (no gain).
#ifndef ZFG_DF_HUD_EVERY
#define ZFG_DF_HUD_EVERY 4
#endif
constexpr uint32_t kHudEvery = ZFG_DF_HUD_EVERY < 1 ? 1u : ZFG_DF_HUD_EVERY > 8 ? 8u : uint32_t(ZFG_DF_HUD_EVERY);
#ifndef ZFG_DF_HUD_REPLACE
#define ZFG_DF_HUD_REPLACE 1
#endif
constexpr bool kHudReplace = ZFG_DF_HUD_REPLACE != 0;
// The rule's weights (shaders/df/df_hudrule.comp, pushed): bias, d, gx, gy, run, sat, run*low-d, then the estimator's gate (the cell weight
// from which a cell is its own layer for ZFG_DF_HUD_EXCLUDE). From D:/dev/zerofg-logs/cnn_hud/night1/rule_noe_s8.json (rule_fit.py --no-e
// --seed 8, fitted on the random raycaster suites over the RZ+ picture; seeds 7-9 agree within 0.1 dB per game clip).
// A lab build (ZFG_DF_HUD_LAB) takes all eight from ZFG_HUD_PARAMS (comma separated): the core-in-the-loop search.
constexpr float kHudRuleWeights[8] = {-2.6982496f, -0.7341298f, -0.1441675f, 3.9950218f, 2.5181661f, 2.7373297f, -0.3798004f, 0.0f};
// RC5 as a product. A character the camera follows stands still on a running world: the search also starts from standing still and from last pair's answer, on the finest level and three above it, when
// that costs at most this share of the level's flow. The flow is solved on the first level no wider than kFlowMaxWidth, and the loop's limit is for 640 wide and follows the picture.
constexpr int kStartLevels = 3;
constexpr float kStartShare = 0.8f;
constexpr int kCameraFineLevels = 2;  // RZ+: the camera start skips the finest level and the two above it
constexpr int kCameraShifts = 25 * 25;  // RZ+: the camera search's candidate shifts, (2 DF_CAM_R + 1)^2 (shaders/df/df_common.glsl)
constexpr uint32_t kFlowMaxWidth = 400;
constexpr float kLoopAt640 = 1.5f;
constexpr int kStillBar = 20;      // thousandths: where the moving samples disagree and A and B agree in place within this, the place is right
constexpr uint32_t kCutLevelWidth = 128;   // the pyramid's level that a scene cut is looked for on (shaders/df/df_cut.comp)
// Standalone RZ only: direct cleanup args, grouped cut, lazy sharp samples,
// identity-store elision and texture-only fine flow. Pyramid retention is separate.
#ifndef ZFG_DF_DENSE_K
#define ZFG_DF_DENSE_K 1   // lab: the densification's weight exponent (1: DIS; higher: the best-matching patch dominates at motion edges)
#endif
#ifndef ZFG_DF_PRODUCT_DROP
#define ZFG_DF_PRODUCT_DROP 512   // product bits to clear (ZEROFG_DF_PRODUCT_DROP); 1.3: 512 off, the Advanced VTF Filter retired by Motion R.A.N.G.E.
#endif
constexpr int kProductOpts = (31 | 32 | 64 | 256 | 512) & ~(ZFG_DF_PRODUCT_DROP);  // RZ+ (2026-11-20): 32 the camera start, 64 the HUD hold; 1.2.1: 256 the flow guided by colour (shaders/df/df_common.glsl), 512 the Advanced VTF Filter (Vector Trail Fill): the halo disguised as the background's motion (shaders/df/df_halo.comp, df_clean_t.comp)

constexpr uint32_t Groups(uint32_t extent, uint32_t local) { return (extent + local - 1) / local; }

// df_common.glsl unpacks two 12-bit counts and a signed high byte.
// A 4096th cell decodes as zero and a scale of 128 becomes negative.
// Retain the per-pixel hold whenever the cell blend cannot be encoded.
constexpr bool HudCellsFit(uint32_t w, uint32_t h, uint32_t scale = 1) {
  return Groups(w, 4) <= 0xfff && Groups(h, 4) <= 0xfff && scale > 0 && scale <= 0x7f;
}
static_assert(HudCellsFit(64, 64, 127) && !HudCellsFit(64, 64, 128));
static_assert(HudCellsFit(16380, 16380));
static_assert(!HudCellsFit(16381, 64) && !HudCellsFit(64, 16381));

ActiveRect ResolveRect(const Image& image) {
  if (image.active_rect.width == 0 || image.active_rect.height == 0) {
    return {0, 0, image.width, image.height};
  }
  return image.active_rect;
}

struct Pass {
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipeline phase_pipeline = VK_NULL_HANDLE;  // the final pass only: its phase form (MFG), same layout and sets, made on first use
  VkDescriptorPool pool = VK_NULL_HANDLE;
  std::vector<VkDescriptorSet> sets;
  uint32_t stride = 0;  // the passes that bind the Reals or the output: this many sets per frame context, one copy for each
};

enum class Stage : uint32_t { kCrop, kDown, kDownB, kUp, kPatch, kPatch1, kDense, kDense1, kFinal, kClean, kCList, kCut, kCam, kHalo, kAlt, kFill, kVote, kFine, kFine1, kEnds, kFinalAll, kCount };

// The push block of every df pass (shaders/df/df_common.glsl).
struct Push {
  int32_t a[4] = {}, b[4] = {}, c[4] = {};
  float p[4] = {};
};
static_assert(sizeof(Push) == 64);

constexpr uint32_t kMostPictures = 3;   // one record makes up to this many pictures of a pair at once (x4)

struct Level {
  uint32_t w = 0, h = 0, nx = 1, ny = 1;
  int32_t flow0 = 0, flow1 = 0;
};

class DfContext final : public AlgorithmContext, public DenseFlowSource {
 public:
  explicit DfContext(const CreateInfo& create_info, uint32_t finest = kFinest, bool starts = false, bool product = false, bool retain_pyramid = false)
      : vulkan_(create_info.vulkan), capabilities_(create_info.capabilities), backend_(create_info.backend), finest_(finest), starts_(starts), product_(product), repair_(product), retain_pyramid_(retain_pyramid), frame_contexts_(std::max(1u, create_info.frame_context_count)) {}

  // ---- the RC6 proposal source (DenseFlowSource) ----
  Status Resize(uint32_t width, uint32_t height, VkFormat input_format) override {
    return Resize(width, height, input_format, VK_FORMAT_A2B10G10R10_UNORM_PACK32);
  }
  VkBuffer flow_buffer() const override { return flow_.buffer(); }
  uint32_t flow_offset() const override { return levels_[finest_].flow0; }
  uint32_t flow_width() const override { return levels_[finest_].w; }
  uint32_t flow_height() const override { return levels_[finest_].h; }
  Status RecordFlow(VkCommandBuffer command_buffer, const Image& previous, const Image& current) override {
    return Record(command_buffer, previous, current, nullptr);
  }
  Status RecordPicture(VkCommandBuffer command_buffer, const Image& previous, const Image& current, const Image& output) override {
    const float phase = picture_phase_;
    const bool repeat = picture_repeat_;
    picture_phase_ = 0.5f;
    picture_repeat_ = false;
    return InterpolateAt(command_buffer, previous, current, phase, output, repeat);
  }
  void SetPicturePhase(float phase, bool repeat) override {
    picture_phase_ = phase;
    picture_repeat_ = repeat;
  }
  void ForgetStart() override { have_last_ = false; }
  void SetPairRepeat(bool repeat) override { pair_repeat_ = repeat; }
  void SetPictureSize(uint32_t width, uint32_t height) override {
    requested_picture_ = {width, height};
  }
  Status RecordPictureFrom(VkCommandBuffer command_buffer, const Image& previous, const Image& current, const Image& picture_previous, const Image& picture_current, const Image& output) override {
    const float phase = picture_phase_;
    const bool repeat = picture_repeat_;
    picture_phase_ = 0.5f;
    picture_repeat_ = false;
    // The final and cleanup passes sample the picture views directly, without a crop.
    auto valid_picture = [&](const Image& image) {
      const ActiveRect rect = ResolveRect(image);
      return image.image && image.view && image.layout != VK_IMAGE_LAYOUT_UNDEFINED &&
             (image.usage & VK_IMAGE_USAGE_SAMPLED_BIT) && image.image != output.image &&
             image.width == PictureW() && image.height == PictureH() && !rect.x && !rect.y &&
             rect.width == image.width && rect.height == image.height;
    };
    if (!output.image || !output.view || output.layout == VK_IMAGE_LAYOUT_UNDEFINED || output.format != output_format_ ||
        output.image == previous.image || output.image == current.image || !valid_picture(picture_previous) || !valid_picture(picture_current)) {
      InvalidatePyramidCache();
      return Status::kInvalidArgument;
    }
    if (!(phase > 0.0f && phase < 1.0f)) {
      InvalidatePyramidCache();
      return Status::kUnsupported;
    }
    return Record(command_buffer, previous, current, &output, &picture_previous, &picture_current, phase, repeat);
  }

  ~DfContext() override { DestroyWorking(); }

  bool Initialize() {
    return dispatch_.Load(vulkan_.instance, vulkan_.device, vulkan_.get_instance_proc_addr) &&
           dispatch_.cmd_pipeline_barrier_2 != nullptr && dispatch_.cmd_blit_image != nullptr &&
           dispatch_.create_sampler != nullptr && LoadIndirect();
  }

  Status Resize(uint32_t width, uint32_t height, VkFormat input_format, VkFormat output_format) override {
    InvalidatePyramidCache();
    flow_ready_ = false;
    start_sequence_ = 0;
    if (width < 64 || height < 64 || width > 16384 || height > 16384) {
      return Status::kInvalidArgument;
    }
    // The shader uses one integer scale for both axes. RC7 halves odd
    // picture extents by truncation, so the final row or column may be extra.
    const uint32_t pw = requested_picture_.width, ph = requested_picture_.height;
    if (pw || ph) {
      const uint32_t scale = pw / width;
      if (pw > 16384 || ph > 16384 || !scale || pw / scale != width || ph / scale != height)
        return Status::kInvalidArgument;
    }
    if (!capabilities_.shader_storage_image_extended_formats_enabled ||
        capabilities_.effective_api_version < VK_API_VERSION_1_3 || !capabilities_.synchronization2_enabled) {
      return Status::kUnsupported;
    }
    const auto input_caps = FormatProperties(input_format);
    const VkFormatFeatureFlags work = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | kSample;
    if ((input_caps.optimalTilingFeatures & kSample) != kSample ||
        !HasOptimalFeatures(VK_FORMAT_R16_SFLOAT, work) || !HasOptimalFeatures(VK_FORMAT_R16G16B16A16_SFLOAT, work) ||
        !HasOptimalFeatures(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT)) {
      return Status::kUnsupported;
    }
    const bool direct = output_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    if (!IsColorBlitTarget(output_format)) return Status::kUnsupported;
    const auto output_caps = FormatProperties(output_format);
    if (!direct && !(output_caps.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
      return Status::kUnsupported;
    }

    DestroyWorking();
    width_ = width;
    height_ = height;
    picture_w_ = pw;
    picture_h_ = ph;
    input_format_ = input_format;
    output_format_ = output_format;
    input_caps_ = input_caps;
    output_caps_ = output_caps;
    direct_output_ = direct;
#ifdef ZFG_DF_DIRECT_RGBA8
    // Resize still requires the blit route. Different pictures can have different usage flags.
    if (output_format == VK_FORMAT_R8G8B8A8_UNORM) direct_output_ = true;
#endif
    const uint32_t needed = VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    use_subgroup_ = backend_ != Backend::kCompat && capabilities_.subgroup_size >= 64 &&
                    (capabilities_.subgroup_min_size == 0 || capabilities_.subgroup_min_size >= 64) &&
                    (capabilities_.subgroup_supported_operations & needed) == needed &&
                    (capabilities_.subgroup_supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    const uint32_t shuffle = VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    use_quad_ = backend_ != Backend::kCompat && capabilities_.subgroup_size >= 8 &&
                (capabilities_.subgroup_min_size == 0 || capabilities_.subgroup_min_size >= 8) &&
                (capabilities_.subgroup_supported_operations & shuffle) == shuffle &&
                (capabilities_.subgroup_supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    PlanLevels();
    // Level zero is a stand-in. Explicit DenseFlowSource levels have to
    // refer to a solved level in this particular pyramid.
    if (finest_ == 0 || finest_ >= levels_.size()) return Status::kInvalidArgument;
    VkPhysicalDeviceProperties props{};
    dispatch_.get_physical_device_properties(vulkan_.physical_device, &props);
    merge_ = repair_ && WavesCount() && props.limits.maxPerStageDescriptorStorageImages >= 6;
    const uint32_t max_size = props.limits.maxImageDimension2D;
    if (width_ > max_size || height_ > max_size || PictureW() > max_size || PictureH() > max_size)
      return Status::kUnsupported;
    const uint32_t max_x = props.limits.maxComputeWorkGroupCount[0];
    // A quad workgroup handles eight patches in a flat dispatch. The
    // subgroup and workgroup variants use X and Y separately.
    if (Groups(max_patches_, 8) > max_x) use_quad_ = false;
    // The repair's search is always the one of eight lanes: where no wave can hold them, a group does.
    group_lanes_ = repair_ && !use_quad_;
    use_quad_ = use_quad_ || group_lanes_;
    // The cleanup list can contain every 16x16 tile. Check the worst case
    // before recording an indirect command whose count comes from the GPU.
    grid_cleanup_ = Groups(PictureW(), 16) * Groups(PictureH(), 16) > max_x;

    Status status = CreateWorkingResources(props.limits.maxStorageBufferRange);
    if (status == Status::kSuccess) status = CreatePasses();
    if (status != Status::kSuccess) {
      DestroyWorking();
      return status;
    }
    BindStaticDescriptors();
    initialized_ = true;
    return Status::kSuccess;
  }

  Status Interpolate(VkCommandBuffer command_buffer, const Image& previous, const Image& current, float phase,
                     const Image& output) override {
    return InterpolateAt(command_buffer, previous, current, phase, output, pair_repeat_);
  }

  // Any phase strictly between the Reals; with `repeat`, another phase of the pair recorded last (only the picture is recorded).
  Status InterpolateAt(VkCommandBuffer command_buffer, const Image& previous, const Image& current, float phase, const Image& output, bool repeat) {
    const Status status = CheckPicture(previous, current, phase, output);
    if (status != Status::kSuccess) {
      InvalidatePyramidCache();
      return status;
    }
    return Record(command_buffer, previous, current, &output, nullptr, nullptr, phase, repeat);
  }

  uint32_t PicturesTogether() const override { return merge_ && direct_output_ ? kMostPictures : 1u; }

  // Two or three pictures of a pair: the repair's final pass makes them in one dispatch where it can write them all itself.
  Status InterpolateAll(VkCommandBuffer command_buffer, const Image& previous, const Image& current, const float* phases, const Image* outputs, uint32_t count) override {
    bool together = merge_ && count >= 2 && count <= kMostPictures;
    for (uint32_t k = 0; k < count; ++k) {
      const Status status = CheckPicture(previous, current, phases[k], outputs[k]);
      if (status != Status::kSuccess) {
        InvalidatePyramidCache();
        return status;
      }
      together = together && Direct(outputs[k]);
    }
    if (!together) return AlgorithmContext::InterpolateAll(command_buffer, previous, current, phases, outputs, count);
    together_ = {phases, outputs, count};
    const Status status = Record(command_buffer, previous, current, &outputs[0], nullptr, nullptr, phases[0], pair_repeat_);
    together_ = {};
    return status;
  }

  Status CheckPicture(const Image& previous, const Image& current, float phase, const Image& output) const {
    if (output.image == VK_NULL_HANDLE || output.view == VK_NULL_HANDLE || output.width != width_ || output.height != height_ ||
        output.format != output_format_ || output.layout == VK_IMAGE_LAYOUT_UNDEFINED || output.image == previous.image ||
        output.image == current.image || !std::isfinite(phase)) {
      return Status::kInvalidArgument;
    }
    return phase > 0.0f && phase < 1.0f ? Status::kSuccess : Status::kUnsupported;
  }

  // The final pass can write this output itself.
  bool Direct(const Image& output) const {
    return direct_output_ && (output.usage & VK_IMAGE_USAGE_STORAGE_BIT) && (Features(output_caps_, output.tiling) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
  }

  // The frame, or with no output (RC6) only the flow. `repeat`: the pair of the last record again, at another phase (MFG): its pyramid,
  // flow and crops are kept and only the picture is recorded.
  Status Record(VkCommandBuffer command_buffer, const Image& previous, const Image& current, const Image* output_or_null, const Image* picture_a = nullptr, const Image* picture_b = nullptr,
                float phase = 0.5f, bool repeat = false) {
    const bool pyramid_was_valid = pyramid_valid_;
    const bool flow_was_ready = flow_ready_;
    // No failed or partially recorded call may advertise a newly prepared B, or a flow another phase could reuse.
    pyramid_valid_ = pyramid_reuse_ = false;
    flow_ready_ = false;
    if (!initialized_ || command_buffer == VK_NULL_HANDLE || previous.image == VK_NULL_HANDLE ||
        previous.view == VK_NULL_HANDLE || current.image == VK_NULL_HANDLE || current.view == VK_NULL_HANDLE ||
        previous.width == 0 || previous.height == 0 || current.width != previous.width ||
        current.height != previous.height || previous.format != input_format_ || current.format != input_format_ ||
        (previous.usage & VK_IMAGE_USAGE_SAMPLED_BIT) == 0 || (current.usage & VK_IMAGE_USAGE_SAMPLED_BIT) == 0 ||
        previous.layout == VK_IMAGE_LAYOUT_UNDEFINED || current.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
      return Status::kInvalidArgument;
    }
    // Only Resize can change the allocated picture. A pending size must
    // not affect flow-only calls, or let RecordPicture use a smaller output.
    if (output_or_null && (requested_picture_.width != picture_w_ || requested_picture_.height != picture_h_ ||
                           output_or_null->width != PictureW() || output_or_null->height != PictureH())) {
      return Status::kInvalidArgument;
    }
    const ActiveRect rect = ResolveRect(previous), current_rect = ResolveRect(current);
    if (rect.width != width_ || rect.height != height_ || current_rect.x != rect.x || current_rect.y != rect.y ||
        current_rect.width != rect.width || current_rect.height != rect.height || rect.x > previous.width ||
        rect.y > previous.height || rect.width > previous.width - rect.x || rect.height > previous.height - rect.y) {
      return Status::kInvalidArgument;
    }
    if (!CanSample(previous) || !CanSample(current) ||
        (picture_a && !CanSample(*picture_a)) || (picture_b && !CanSample(*picture_b))) {
      return Status::kUnsupported;
    }
    // A physical image larger than the picture, or a picture that does not start at (0, 0), is cropped into a tight copy first (the
    // texture reads clamp to the image, not to the rectangle).
    const bool crop = rect.x != 0 || rect.y != 0 || previous.width != width_ || previous.height != height_;
    if (crop) {
      if (input_format_ != VK_FORMAT_A2B10G10R10_UNORM_PACK32) return Status::kUnsupported;
      const Status status = EnsureCropImages();
      if (status != Status::kSuccess) return status;
    }
    bool write_direct = false;
    if (output_or_null) {
      const auto flags = Features(output_caps_, output_or_null->tiling);
      const bool storage = direct_output_ && (output_or_null->usage & VK_IMAGE_USAGE_STORAGE_BIT);
      write_direct = storage && (flags & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
      if (!write_direct) {
        if (!(output_or_null->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
          return storage ? Status::kUnsupported : Status::kInvalidArgument;
        // Even a direct-capable format can arrive without storage usage.
        if (!(flags & VK_FORMAT_FEATURE_BLIT_DST_BIT)) return Status::kUnsupported;
      }
    }

    phase_ = phase;
    if (output_or_null && !EnsurePicturePipelines(write_direct)) return Status::kVulkanError;
    if (together_.count) {
      const Status status = EnsureTogether();
      if (status != Status::kSuccess) return status;
    }
    // Another phase of the pair just recorded keeps that record's pyramid banks, flow and crops.
    repeat = repeat && flow_was_ready && output_or_null != nullptr;
    if (!repeat) {
      pyramid_reuse_ = retain_pyramid_ && pyramid_was_valid && previous.sequence != 0 && current.sequence != 0 &&
                       previous.sequence == pyramid_identity_.sequence && previous.width == pyramid_identity_.width &&
                       previous.height == pyramid_identity_.height && previous.format == pyramid_identity_.format &&
                       rect.x == pyramid_identity_.rect.x && rect.y == pyramid_identity_.rect.y &&
                       rect.width == pyramid_identity_.rect.width && rect.height == pyramid_identity_.rect.height;
      pyramid_a_ = pyramid_reuse_ ? pyramid_b_ : 0u;
      pyramid_b_ = 1u - pyramid_a_;
      // The flow starts from last pair's answer only when this pair continues it (zerofg.h, Image::sequence): a pair whose A is known
      // and is not the B of the last record starts from nothing. An unknown A (0: the HUD layer's pictures) keeps the start, a candidate
      // that loses where it does not fit.
      if (previous.sequence != 0 && start_sequence_ != 0 && previous.sequence != start_sequence_) have_last_ = false;
    }

    // The record before may still be running: this one takes the next copy of the sets it writes.
    slot_ = (slot_ + 1) % frame_contexts_;
    const VkImageView view_a = crop ? tight_[0].view() : previous.view;
    const VkImageView view_b = crop ? tight_[1].view() : current.view;
    const VkImageLayout layout_a = crop ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : previous.layout;
    const VkImageLayout layout_b = crop ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : current.layout;
    // Keep descriptor infos stable while queuing writes, then update all per-record image bindings in one Vulkan call.
    std::vector<VkDescriptorImageInfo> descriptor_infos;
    std::vector<VkWriteDescriptorSet> descriptor_writes;
    // The writes point into the infos, so these must never grow: 6 for the final pass, the cleanup and the halo, 4 for the crop, and at most
    // 5 + 2 + 3 * kMostPictures for the pictures made together.
    const size_t descriptor_capacity = levels_.size() * 4 + 17 + 3 * kMostPictures;
    descriptor_infos.reserve(descriptor_capacity);
    descriptor_writes.reserve(descriptor_capacity);
    for (Stage stage : {Stage::kDown, Stage::kDownB}) {
      if (stage == Stage::kDownB && !retain_pyramid_) continue;
      for (uint32_t level = 0; level < uint32_t(levels_.size()); ++level) {
        const uint32_t set = Copy(stage, PyramidSet(level));
        QueueSampled(stage, set, 13, view_a, layout_a, descriptor_infos, descriptor_writes);
        QueueSampled(stage, set, 14, view_b, layout_b, descriptor_infos, descriptor_writes);
      }
    }
    QueueSampled(Stage::kFinal, Copy(Stage::kFinal, 0), 13, picture_a ? picture_a->view : view_a,
                 picture_a ? picture_a->layout : layout_a, descriptor_infos, descriptor_writes);
    QueueSampled(Stage::kFinal, Copy(Stage::kFinal, 0), 14, picture_b ? picture_b->view : view_b,
                 picture_b ? picture_b->layout : layout_b, descriptor_infos, descriptor_writes);
    // The halo disguise and cleanup read the same Reals as the final pass, in this flight's copy of the sets.
    for (Stage stage : {Stage::kClean, Stage::kHalo}) {
      QueueSampled(stage, Copy(stage, 0), 13, picture_a ? picture_a->view : view_a,
                   picture_a ? picture_a->layout : layout_a, descriptor_infos, descriptor_writes);
      QueueSampled(stage, Copy(stage, 0), 14, picture_b ? picture_b->view : view_b,
                   picture_b ? picture_b->layout : layout_b, descriptor_infos, descriptor_writes);
    }
    if (together_.count) {
      const uint32_t set = Copy(Stage::kFinalAll, 0), last = together_.count - 1;
      QueueSampled(Stage::kFinalAll, set, 13, view_a, layout_a, descriptor_infos, descriptor_writes);
      QueueSampled(Stage::kFinalAll, set, 14, view_b, layout_b, descriptor_infos, descriptor_writes);
      constexpr uint32_t kOut[kMostPictures] = {20, 18, 21};
      // With two pictures the third's places hold the second's images: nothing writes them, and they are in the layout the layers ask for.
      for (uint32_t k = 0; k < kMostPictures; ++k)
        QueueStorageImage(Stage::kFinalAll, set, kOut[k], together_.outputs[std::min(k, last)].view, descriptor_infos, descriptor_writes);
      QueueStorageImage(Stage::kFinalAll, set, 12, middle_more_[0].view(), descriptor_infos, descriptor_writes);
      QueueStorageImage(Stage::kFinalAll, set, 17, middle_more_[last - 1].view(), descriptor_infos, descriptor_writes);
      for (uint32_t k = 0; k <= last; ++k) {
        const uint32_t clean = Copy(Stage::kClean, k);
        if (k) {  // the first one's Reals are queued above
          QueueSampled(Stage::kClean, clean, 13, view_a, layout_a, descriptor_infos, descriptor_writes);
          QueueSampled(Stage::kClean, clean, 14, view_b, layout_b, descriptor_infos, descriptor_writes);
        }
        QueueStorageImage(Stage::kClean, clean, 20, together_.outputs[k].view, descriptor_infos, descriptor_writes);
      }
    } else if (output_or_null) {
      QueueStorageImage(Stage::kClean, Copy(Stage::kClean, 0), 20,
                        write_direct ? output_or_null->view : fallback_output_.view(), descriptor_infos, descriptor_writes);
      QueueStorageImage(Stage::kFinal, Copy(Stage::kFinal, 0), 20,
                        write_direct ? output_or_null->view : fallback_output_.view(), descriptor_infos, descriptor_writes);
    }
    if (crop) {
      QueueSampled(Stage::kCrop, Copy(Stage::kCrop, 0), 0, previous.view, previous.layout, descriptor_infos, descriptor_writes);
      QueueStorageImage(Stage::kCrop, Copy(Stage::kCrop, 0), 1, tight_[0].view(), descriptor_infos, descriptor_writes);
      QueueSampled(Stage::kCrop, Copy(Stage::kCrop, 1), 0, current.view, current.layout, descriptor_infos, descriptor_writes);
      QueueStorageImage(Stage::kCrop, Copy(Stage::kCrop, 1), 1, tight_[1].view(), descriptor_infos, descriptor_writes);
    }
    assert(descriptor_infos.size() <= descriptor_capacity);
    if (!descriptor_writes.empty()) {
      dispatch_.update_descriptor_sets(vulkan_.device, uint32_t(descriptor_writes.size()), descriptor_writes.data(), 0, nullptr);
    }

#ifdef ZFG_DF_PROFILE
    ProfBegin(command_buffer);
#endif
    // What the earlier submissions of this queue wrote is visible to this record, and this record's writes do not overtake their reads.
    // The internal images' layout changes below wait for this barrier too: their source stage is one it ends at (compute).
    MemoryBarrier(command_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    if (crop && !repeat) RecordCrop(command_buffer, rect);
    RecordFrame(command_buffer, output_or_null, write_direct, !repeat);
    if (!repeat) start_sequence_ = current.sequence;
    flow_ready_ = true;
    // A can be unknown on a miss (RC7 forwards 0 unless its full source-geometry
    // check certified continuity); a known, freshly prepared B still seeds the next call.
    if (retain_pyramid_ && current.sequence != 0) {
      pyramid_identity_ = {current.sequence, current.width, current.height, current.format, current_rect};
      pyramid_valid_ = true;
    }
    return Status::kSuccess;
  }

 private:
  uint32_t PictureW() const { return picture_w_ ? picture_w_ : width_; }
  uint32_t PictureH() const { return picture_h_ ? picture_h_ : height_; }
  // RC6/RC7 consume flow_buffer() as FP32, so their source contexts must
  // neither omit that store nor skip a cleanup summary its shader expects.
  // With the HUD rule (and ZFG_DF_HUD_REPLACE, the default) the rule stands in for RZ+'s per-pixel hold (bit 64).
  int ProductOpts() const { return product_ ? (HudRule() && kHudReplace ? kProductOpts & ~64 : kProductOpts) : 0; }
  // The final pass's form: the texture form, the sharp colour, the compact words, the output written here and the cleanup only around doubts.
  int FinalOpts() const { return 1 | 2 | 1024 | 2048 | (starts_ ? 64 : 0) | (product_ ? 4096 | 8192 : 0); }
  // The repair's list has a byte for each of a tile's two places, up to 256 tiles a side; a larger picture's has two (df_clist_r.comp).
  int WideList() const { return repair_ && (PictureW() > 4096 || PictureH() > 4096) ? 4 : 0; }
  int CleanOpts() const { return (grid_cleanup_ ? 2 : 1) | WideList(); }
  // The repair's final pass counts its doubts once per wave (df_final_r.comp): a ballot in compute shaders. A device without it, and Compat, count them
  // once per pixel: the same picture, each one in a call of its own.
  bool WavesCount() const {
    return backend_ != Backend::kCompat && (capabilities_.subgroup_supported_operations & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0 &&
           (capabilities_.subgroup_supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
  }
  // The repair's fine look (df_fine.comp) takes the search's waves: eight patches in each.
  bool FineLook() const { return repair_; }
  bool Phased() const { return std::abs(phase_ - 0.5f) > 0.0001f; }
  bool PerPixelHud() const { return (ProductOpts() & 64) != 0; }
  bool HudRule() const { return product_ && kHudRule && width_ && HudCellsFit(width_, height_, PictureW() / width_); }
  bool HudCells() const { return HudRule() && !repair_; }   // the repair finds the HUD without them (df_vote.comp)
  // The rule's cells lie on the flow's Reals (the search reads them); the apply maps the picture onto them.
  uint32_t RuleCellsW() const { return Groups(width_, 4); }
  uint32_t RuleCellsH() const { return Groups(height_, 4); }
  // The blend's word for the final pass (pc.c.w) and the cleanup (pc.c.x), df_common.glsl hud_rule_blend: cells across | down << 12 |
  // the picture's scale over the flow's << 24; 0 = no blend. The repair's vote reads it as a switch.
  int32_t HudBlendWord() const {
    return HudRule() && kHudApply ? int32_t(RuleCellsW() | (RuleCellsH() << 12) | ((PictureW() / width_) << 24)) : 0;
  }
  // The patch search's, the camera's and the finest densification's word for the rule's cells (df_patch_q.comp): 0 = no exclusion. The quad search only.
  int32_t HudExcludeWord() const { return HudCells() && kHudExclude && use_quad_ ? int32_t(RuleCellsW() | (RuleCellsH() << 16)) : 0; }
  void InvalidatePyramidCache() {
    pyramid_valid_ = pyramid_reuse_ = false;
    pyramid_a_ = 0;
    pyramid_b_ = 1;
    pyramid_identity_ = {};
  }
  static bool PyramidStage(Stage stage) {
    return stage == Stage::kDown || stage == Stage::kDownB || stage == Stage::kPatch || stage == Stage::kPatch1 ||
           stage == Stage::kDense || stage == Stage::kDense1 || stage == Stage::kCut || stage == Stage::kCam ||
           stage == Stage::kFine || stage == Stage::kFine1;
  }
  uint32_t PyramidSet(uint32_t level) const {
    return level + (retain_pyramid_ ? pyramid_a_ * uint32_t(levels_.size()) : 0u);
  }
  const OwnedImage& PyramidBank(uint32_t bank, uint32_t level) const { return bank == 0 ? pyr_a_[level] : pyr_b_[level]; }
  bool LoadIndirect() {
    cmd_dispatch_indirect_ = reinterpret_cast<PFN_vkCmdDispatchIndirect>(dispatch_.get_device_proc_addr(vulkan_.device, "vkCmdDispatchIndirect"));
    return cmd_dispatch_indirect_ != nullptr;
  }

  // ---- capabilities ------------------------------------------------------------------------------------------------------------------------
  static constexpr VkFormatFeatureFlags kSample =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
  VkFormatProperties FormatProperties(VkFormat format) const {
    VkFormatProperties properties{};
    if (format != VK_FORMAT_UNDEFINED)
      dispatch_.get_physical_device_format_properties(vulkan_.physical_device, format, &properties);
    return properties;
  }
  static VkFormatFeatureFlags Features(const VkFormatProperties& props, VkImageTiling tiling) {
    if (tiling == VK_IMAGE_TILING_OPTIMAL) return props.optimalTilingFeatures;
    if (tiling == VK_IMAGE_TILING_LINEAR) return props.linearTilingFeatures;
    return 0;  // A DRM modifier requires its own format query.
  }
  bool CanSample(const Image& image) const {
    // RecordPictureFrom can supply larger Reals in a different format.
    const auto caps = image.format == input_format_ ? input_caps_ : FormatProperties(image.format);
    return (Features(caps, image.tiling) & kSample) == kSample;
  }
  bool HasOptimalFeatures(VkFormat format, VkFormatFeatureFlags features) const {
    return (FormatProperties(format).optimalTilingFeatures & features) == features;
  }

  // ---- geometry ----------------------------------------------------------------------------------------------------------------------------
  // The pyramid halves until the shorter side is at most 2 P + 8 (the laboratory's rule); level 0 (the full-resolution luma) is never built:
  // level 1 comes from the Reals. The flow buffers hold the solved levels (finest_ and coarser), both directions next to each other.
  void PlanLevels() {
    levels_.clear();
    Level l0;
    l0.w = width_;
    l0.h = height_;
    levels_.push_back(l0);
    while (std::min(levels_.back().w, levels_.back().h) > uint32_t(2 * kPatch + 8) && levels_.size() < kMaxLevels) {
      Level l;
      l.w = (levels_.back().w + 1) / 2;
      l.h = (levels_.back().h + 1) / 2;
      levels_.push_back(l);
    }
    have_last_ = false;
    if (product_) {
      finest_ = 1;
      while (finest_ < 3 && (width_ >> finest_) > kFlowMaxWidth) ++finest_;
      finest_ = std::min<uint32_t>(finest_, uint32_t(levels_.size()) - 1);
    }
    int32_t flow = 0;
    max_patches_ = 1;
    for (size_t i = 1; i < levels_.size(); ++i) {
      Level& l = levels_[i];
      l.nx = l.w >= uint32_t(kPatch) ? (l.w - kPatch + kStride - 1) / kStride + 1 : 1;
      l.ny = l.h >= uint32_t(kPatch) ? (l.h - kPatch + kStride - 1) / kStride + 1 : 1;
      if (i >= finest_) {
        l.flow0 = flow;
        l.flow1 = flow + int32_t(l.w * l.h);
        flow += int32_t(2 * l.w * l.h);
        max_patches_ = std::max(max_patches_, l.nx * l.ny);
      }
    }
    flow_vectors_ = uint32_t(flow);
  }

  // ---- resources ---------------------------------------------------------------------------------------------------------------------------
  Status CreateWorkingResources(VkDeviceSize max_range) {
    // Each buffer is bound in full (VK_WHOLE_SIZE). Plan the allocation
    // and check the descriptor ranges before creating even the pyramid.
    struct BufferPlan {
      OwnedBuffer* buffer;
      VkDeviceSize size;
      VkBufferUsageFlags extra = 0;
    };
    const VkDeviceSize pixels = VkDeviceSize(PictureW()) * PictureH();
    const VkDeviceSize blocks = VkDeviceSize(Groups(PictureW(), 4)) * Groups(PictureH(), 4);
    const BufferPlan buffers[] = {
        // Behind the levels' flows, a vector a texel of the finest one: where two motions meet (df_ends.comp).
        {&flow_, VkDeviceSize(std::max(1u, flow_vectors_) + (repair_ ? levels_[finest_].w * levels_[finest_].h : 0u)) * 8},
        // The repair's search leaves how well each patch matches behind the patches (df_patch_q.comp).
        {&patch_flow_, VkDeviceSize(max_patches_) * (repair_ ? 32 : 16)},
        {&middle_, repair_ ? 16 : pixels * 4},   // the repair's is an image: middle_image_
        {&dummy_, 256},
        {&clean_, merge_ ? kMostPictures * PictureBytes() : kHeaderBytes + VkDeviceSize(TileWords()) * sizeof(uint32_t), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT},
        {&halo_, (ProductOpts() & 512) != 0 ? blocks * 3 * 4 : 4},
#ifdef ZFG_DF_ALT_PASS
        {&alt_, VkDeviceSize(levels_[finest_].w) * levels_[finest_].h * 4 * 4},
#endif
        {&hud_runs_, PerPixelHud() ? pixels * 4 : 0},
        // The rule's cells and numbers; in the repair a word a flow texel, how long something has stood there (df_vote.comp).
        {&rule_cells_, (HudCells() ? VkDeviceSize(RuleCellsW()) * RuleCellsH() * 3 + 8 : HudRule() ? VkDeviceSize(levels_[finest_].w) * levels_[finest_].h : 1) * 4},
    };
    for (const auto& plan : buffers) {
      if (plan.size > max_range) return Status::kUnsupported;
    }

    const VkImageUsageFlags work = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    for (size_t l = 0; l < levels_.size(); ++l) {
      // Level 0 is a 1 x 1 stand-in: level 1's pass binds it as its finer level but reads the Reals.
      const uint32_t w = l == 0 ? 1 : levels_[l].w, h = l == 0 ? 1 : levels_[l].h;
      Status status = pyr_a_[l].Create(vulkan_, dispatch_, w, h, VK_FORMAT_R16_SFLOAT, work);
      if (status != Status::kSuccess) return status;
      status = pyr_b_[l].Create(vulkan_, dispatch_, w, h, VK_FORMAT_R16_SFLOAT, work);
      if (status != Status::kSuccess) return status;
    }
    const Level& finest = levels_[finest_];
    for (OwnedImage& image : flow_image_) {
      // RGBA16F: rg the flow, b its Real's luma at the texel (the guide of the colour-guided read), a the repair's mark (else free).
      const Status status = image.Create(vulkan_, dispatch_, finest.w, finest.h, VK_FORMAT_R16G16B16A16_SFLOAT, work);
      if (status != Status::kSuccess) return status;
    }
    for (OwnedImage& image : fill_image_) {
      if (!repair_) break;
      const Status status = image.Create(vulkan_, dispatch_, finest.w, finest.h, VK_FORMAT_R16G16B16A16_SFLOAT, work);
      if (status != Status::kSuccess) return status;
    }
    if (repair_) {
      const Status status = middle_image_.Create(vulkan_, dispatch_, PictureW(), PictureH(), VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      if (status != Status::kSuccess) return status;
    }
    Status status = fallback_output_.Create(vulkan_, dispatch_, PictureW(), PictureH(), VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (status != Status::kSuccess) return status;

    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    for (const auto& plan : buffers) {
      if (plan.size == 0) continue;  // Optional per-pixel HUD hold.
      status = plan.buffer->Create(vulkan_, dispatch_, plan.size, storage | plan.extra);
      if (status != Status::kSuccess) return status;
    }
    hud_runs_zeroed_ = rule_cells_zeroed_ = false;
    rule_pair_ = 0;

    VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = sampler_info.addressModeV = sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.minLod = 0.0f;
    sampler_info.maxLod = 0.0f;
    if (dispatch_.create_sampler(vulkan_.device, &sampler_info, vulkan_.allocator, &sampler_) != VK_SUCCESS) {
      return Status::kVulkanError;
    }
    return Status::kSuccess;
  }

  // What only several pictures at once need: made when they are first asked for.
  Status EnsureTogether() {
    for (uint32_t k = 1; k < kMostPictures; ++k) {
      OwnedImage& image = middle_more_[k - 1];
      if (image.image() != VK_NULL_HANDLE) continue;
      const Status status = image.Create(vulkan_, dispatch_, PictureW(), PictureH(), VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      if (status != Status::kSuccess) return status;
      for (uint32_t set = k; set < uint32_t(P(Stage::kClean).sets.size()); set += P(Stage::kClean).stride)
        BindSampled(Stage::kClean, set, 9, image.view(), VK_IMAGE_LAYOUT_GENERAL);
    }
    return Status::kSuccess;
  }

  Status EnsureCropImages() {
    if (tight_[0].image() != VK_NULL_HANDLE) return Status::kSuccess;
    for (OwnedImage& image : tight_) {
      const Status status = image.Create(vulkan_, dispatch_, width_, height_, VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      if (status != Status::kSuccess) return status;
    }
    return Status::kSuccess;
  }

  // ---- passes ------------------------------------------------------------------------------------------------------------------------------
  bool CreatePipeline(VkPipelineLayout layout, const uint32_t* code, size_t bytes, int dir, int opts, VkPipeline* pipeline, const float* times = nullptr) {
#ifdef ZFG_DF_PROFILE
    // The lab's shader swap: ZFG_SPV_DIR/clean.spv, final.spv or final_phase.spv, where present, instead of the built-in one.
    std::vector<uint32_t> swap;
    const char* name = code == zerofg_df_clean_t_spv || code == zerofg_df_clean_r_spv ? "clean" : code == zerofg_df_final_spv || code == zerofg_df_final_r_spv ? "final" : code == zerofg_df_final_phase_spv || code == zerofg_df_final_phase_r_spv ? "final_phase" : code == zerofg_df_final_all_r_spv ? "final_all"
                       : code == zerofg_df_clist_spv || code == zerofg_df_clist_r_spv ? "clist" : code == zerofg_df_fill_spv ? "fill" : code == zerofg_df_vote_spv ? "vote" : code == zerofg_df_fine_spv ? "fine" : nullptr;
    if (const char* folder = std::getenv("ZFG_SPV_DIR"); folder && name) {
      char path[512];
      std::snprintf(path, sizeof(path), "%s/%s.spv", folder, name);
      if (std::FILE* file = std::fopen(path, "rb")) {
        uint32_t word;
        while (std::fread(&word, 4, 1, file) == 1) swap.push_back(word);
        std::fclose(file);
        code = swap.data();
        bytes = swap.size() * 4;
        std::fprintf(stderr, "df_profile swapped %s\n", path);
      }
    }
#endif
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = bytes;
    smi.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    if (dispatch_.create_shader_module(vulkan_.device, &smi, vulkan_.allocator, &module) != VK_SUCCESS) {
      return false;
    }
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    int spec_values[6] = {dir, opts, ProductOpts()};
    if (times) std::memcpy(&spec_values[3], times, 3 * sizeof(float));
    const VkSpecializationMapEntry spec_entries[6] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}, {4, 16, 4}, {5, 20, 4}};
    const VkSpecializationInfo spec_info{times ? 6u : 3u, spec_entries, sizeof(spec_values), spec_values};
    cpi.stage.pSpecializationInfo = &spec_info;
    cpi.layout = layout;
    const VkPipelineCache cache =
        vulkan_.pipeline_cache ? vulkan_.pipeline_cache(vulkan_.device) : VK_NULL_HANDLE;
    const VkResult result = dispatch_.create_compute_pipelines(
        vulkan_.device, cache, 1, &cpi, vulkan_.allocator, pipeline);
    dispatch_.destroy_shader_module(vulkan_.device, module, vulkan_.allocator);
    return result == VK_SUCCESS;
  }

  // Compile the phase form only on the first record off the middle. The descriptor
  // layouts are identical, but the storage image type must match the actual target.
  bool EnsurePicturePipelines(bool write_direct) {
    Pass& final_pass = P(Stage::kFinal);
#ifdef ZFG_DF_DIRECT_RGBA8
    if (write_direct && output_format_ == VK_FORMAT_R8G8B8A8_UNORM) {
      if ((product_ || kBaseClean) && !rgba8_clean_ &&
          !CreateForm(P(Stage::kClean).layout, zerofg_df_clean_t_rgba8_spv, zerofg_df_clean_r_rgba8_spv, CleanOpts(), &rgba8_clean_))
        return false;
      if (together_.count) return EnsureAll(zerofg_df_final_all_r_rgba8_spv, sizeof(zerofg_df_final_all_r_rgba8_spv));
      if (Phased())
        return rgba8_phase_ || (WavesCount() ? CreateForm(final_pass.layout, zerofg_df_final_phase_rgba8_spv, zerofg_df_final_phase_r_rgba8_spv, FinalOpts(), &rgba8_phase_)
                                             : CreateForm(final_pass.layout, zerofg_df_final_phase_rgba8_spv, zerofg_df_final_r_nw_rgba8_spv, FinalOpts(), &rgba8_phase_));
      return rgba8_final_ || (WavesCount() ? CreateForm(final_pass.layout, zerofg_df_final_rgba8_spv, zerofg_df_final_r_rgba8_spv, FinalOpts(), &rgba8_final_)
                                           : CreateForm(final_pass.layout, zerofg_df_final_rgba8_spv, zerofg_df_final_r_nw_rgba8_spv, FinalOpts(), &rgba8_final_));
    }
#else
    (void)write_direct;
#endif
    if (together_.count) return EnsureAll(zerofg_df_final_all_r_spv, sizeof(zerofg_df_final_all_r_spv));
    if (!Phased()) return true;
    return final_pass.phase_pipeline != VK_NULL_HANDLE ||
           (WavesCount() ? CreateForm(final_pass.layout, zerofg_df_final_phase_spv, zerofg_df_final_phase_r_spv, FinalOpts(), &final_pass.phase_pipeline)
                         : CreateForm(final_pass.layout, zerofg_df_final_phase_spv, zerofg_df_final_r_nw_spv, FinalOpts(), &final_pass.phase_pipeline));
  }

  bool EnsureAll(const uint32_t* code, size_t bytes) {
    float even[3] = {};   // the usual times are constants of the program: 3 to 6 % less of the pass on an Adreno 840
    for (uint32_t k = 0; k < together_.count; ++k) even[k] = EvenTime(k);
    VkPipeline& pipeline = AllPipeline();
    return pipeline != VK_NULL_HANDLE || CreatePipeline(P(Stage::kFinalAll).layout, code, bytes, int(together_.count), FinalOpts(), &pipeline, Even() ? even : nullptr);
  }

  // The pictures stand evenly between the two Reals: thirds (x3) or quarters (x4).
  float EvenTime(uint32_t k) const { return float(k + 1) / float(together_.count + 1); }
  bool Even() const {
    for (uint32_t k = 0; k < together_.count; ++k) {
      if (std::fabs(together_.phases[k] - EvenTime(k)) > 1e-5f) return false;
    }
    return true;
  }
  VkPipeline& AllPipeline() { return all_pipeline_[Even() ? 1 : 0][together_.count - 2]; }

  // The program as it always was, or the one built for the repair's mark.
  template <size_t N, size_t M>
  bool CreateForm(VkPipelineLayout layout, const uint32_t (&plain)[N], const uint32_t (&repaired)[M], int opts, VkPipeline* pipeline) {
    return repair_ ? CreatePipeline(layout, repaired, sizeof(repaired), 0, opts, pipeline) : CreatePipeline(layout, plain, sizeof(plain), 0, opts, pipeline);
  }

  bool MakePass(Pass* pass, const uint32_t* code, size_t bytes, const std::vector<VkDescriptorType>& bindings, uint32_t push_bytes,
                uint32_t set_count, int dir = 0, int opts = 0) {
    std::vector<VkDescriptorSetLayoutBinding> layout_bindings;
    for (uint32_t i = 0; i < bindings.size(); ++i) {
      VkDescriptorSetLayoutBinding b{};
      b.binding = Place(Stage(pass - passes_.data()), i);
      b.descriptorType = bindings[i];
      b.descriptorCount = 1;
      b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      layout_bindings.push_back(b);
    }
    VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl.bindingCount = uint32_t(layout_bindings.size());
    dsl.pBindings = layout_bindings.data();
    if (dispatch_.create_descriptor_set_layout(vulkan_.device, &dsl, vulkan_.allocator, &pass->set_layout) != VK_SUCCESS) {
      return false;
    }
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &pass->set_layout;
    pl.pushConstantRangeCount = push_bytes ? 1 : 0;
    pl.pPushConstantRanges = &range;
    if (dispatch_.create_pipeline_layout(vulkan_.device, &pl, vulkan_.allocator, &pass->layout) != VK_SUCCESS) {
      return false;
    }
    if (code && !CreatePipeline(pass->layout, code, bytes, dir, opts, &pass->pipeline)) {
      return false;
    }
    std::vector<VkDescriptorPoolSize> sizes;
    for (VkDescriptorType type : bindings) {
      auto it = std::find_if(sizes.begin(), sizes.end(), [&](const VkDescriptorPoolSize& s) { return s.type == type; });
      if (it == sizes.end()) sizes.push_back({type, set_count});
      else it->descriptorCount += set_count;
    }
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = set_count;
    dpi.poolSizeCount = uint32_t(sizes.size());
    dpi.pPoolSizes = sizes.data();
    if (dispatch_.create_descriptor_pool(vulkan_.device, &dpi, vulkan_.allocator, &pass->pool) != VK_SUCCESS) {
      return false;
    }
    std::vector<VkDescriptorSetLayout> layouts(set_count, pass->set_layout);
    pass->sets.assign(set_count, VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsa.descriptorPool = pass->pool;
    dsa.descriptorSetCount = set_count;
    dsa.pSetLayouts = layouts.data();
    return dispatch_.allocate_descriptor_sets(vulkan_.device, &dsa, pass->sets.data()) == VK_SUCCESS;
  }

  // The df passes share one layout (shaders/df/df_common.glsl): 0..8 and 19 buffers, 9 and 10 the level's textures, 11 and 12 its storage views,
  // 13 and 14 the Reals, 15 and 16 the flow textures, 17 and 18 their storage views; the final pass and the cleanup add 20, the output image, and 25, the cleanup's tiles.
  // Where each of a df pass's resources (numbered as DfBindings lists them) stands in the shaders' table (df_common.glsl). What is sampled comes first: Turnip
  // reads a texture in one instruction only from the table's first sixteen places, and further on sets an address and waits for it before every read.
  static constexpr uint32_t kPlace[] = {8, 9, 6, 7, 10, 11, 12, 13, 14, 4, 5, 15, 16, 0, 1, 2, 3, 17, 18, 19, 20, 21, 22, 23, 24, 25};
  static uint32_t Place(Stage stage, uint32_t binding) { return stage == Stage::kCrop ? binding : kPlace[binding]; }   // the crop is no df pass

  static std::vector<VkDescriptorType> DfBindings(bool with_output, bool with_tiles = false) {
    const VkDescriptorType kSampler = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const VkDescriptorType kImage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDescriptorType kBuffer = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    std::vector<VkDescriptorType> b(9, kBuffer);
    b.insert(b.end(), {kSampler, kSampler, kImage, kImage, kSampler, kSampler, kSampler, kSampler, kImage, kImage, kBuffer});
    if (with_output || with_tiles) b.push_back(with_output ? kImage : kBuffer);
    if (with_tiles) b.insert(b.end(), {kBuffer, kBuffer, kBuffer, kBuffer, kBuffer});
    return b;
  }

  // The final pass for several pictures: its last output in the place of the lab's buffer after the output's.
  static std::vector<VkDescriptorType> AllBindings() {
    std::vector<VkDescriptorType> b = DfBindings(true, true);
    b[21] = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    return b;
  }

  Status CreatePasses() {
    const uint32_t pictures = merge_ ? kMostPictures : 1u;
    // Both physical A/B orientations are immutable descriptor tables. Only the
    // Down tables' source Reals are updated, in their existing per-flight copies.
    const uint32_t sets = uint32_t(levels_.size()) * (retain_pyramid_ ? 2u : 1u);
    const VkDescriptorType kSampler = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const VkDescriptorType kImage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const uint32_t* patch_code = group_lanes_ ? zerofg_df_patch_r_nw_spv : use_quad_ && repair_ ? zerofg_df_patch_r_spv : use_quad_ ? zerofg_df_patch_q8_spv : use_subgroup_ ? zerofg_df_patch_sg_spv : zerofg_df_patch_wg_spv;
    const size_t patch_bytes = group_lanes_ ? sizeof(zerofg_df_patch_r_nw_spv) : use_quad_ && repair_ ? sizeof(zerofg_df_patch_r_spv) : use_quad_ ? sizeof(zerofg_df_patch_q8_spv)
                               : use_subgroup_ ? sizeof(zerofg_df_patch_sg_spv) : sizeof(zerofg_df_patch_wg_spv);
    // Known when a pipeline is built: the direction (the eight-patch search and the densification, one pipeline each), the final pass's form (the texture form, the sharp colour, the compact words, the output written here
    // and the cleanup only around doubts), the densification's weight exponent, the listed cleanup.
    const int final_opts = FinalOpts();
    const int down_opts = HudCells() ? 0 : 4;
    const uint32_t* dense_code = repair_ ? zerofg_df_dense_r_spv : zerofg_df_dense_spv;
    const int dense_opts = !repair_ ? ZFG_DF_DENSE_K : 1;   // the repair's: the patches carry how well they match
    const size_t dense_bytes = repair_ ? sizeof(zerofg_df_dense_r_spv) : sizeof(zerofg_df_dense_spv);
    const bool waves = WavesCount();
    const uint32_t* final_code = !repair_ ? zerofg_df_final_spv : waves ? zerofg_df_final_r_spv : zerofg_df_final_r_nw_spv;
    const size_t final_bytes = !repair_ ? sizeof(zerofg_df_final_spv) : waves ? sizeof(zerofg_df_final_r_spv) : sizeof(zerofg_df_final_r_nw_spv);
    const uint32_t* fine_code = group_lanes_ ? zerofg_df_fine_nw_spv : zerofg_df_fine_spv;
    const size_t fine_bytes = group_lanes_ ? sizeof(zerofg_df_fine_nw_spv) : sizeof(zerofg_df_fine_spv);
    const uint32_t* clean_code = repair_ ? zerofg_df_clean_r_spv : zerofg_df_clean_t_spv;
    const size_t clean_bytes = repair_ ? sizeof(zerofg_df_clean_r_spv) : sizeof(zerofg_df_clean_t_spv);
    const uint32_t* cam_code = repair_ ? zerofg_df_cam_r_spv : zerofg_df_cam_spv;
    const size_t cam_bytes = repair_ ? sizeof(zerofg_df_cam_r_spv) : sizeof(zerofg_df_cam_spv);
    const uint32_t* clist_code = repair_ ? zerofg_df_clist_r_spv : zerofg_df_clist_spv;
    const size_t clist_bytes = repair_ ? sizeof(zerofg_df_clist_r_spv) : sizeof(zerofg_df_clist_spv);
    const bool ok =
        MakePass(&passes_[uint32_t(Stage::kCrop)], zerofg_rc3_crop_spv, sizeof(zerofg_rc3_crop_spv), {kSampler, kImage}, 24, 2 * frame_contexts_) &&
        MakePass(&passes_[uint32_t(Stage::kDown)], zerofg_df_down_spv, sizeof(zerofg_df_down_spv), DfBindings(false), 64, sets * frame_contexts_, 0, down_opts) &&
        (!retain_pyramid_ || MakePass(&passes_[uint32_t(Stage::kDownB)], zerofg_df_down_spv, sizeof(zerofg_df_down_spv), DfBindings(false), 64, sets * frame_contexts_, 0, 2 | down_opts)) &&
        MakePass(&passes_[uint32_t(Stage::kUp)], zerofg_df_up_spv, sizeof(zerofg_df_up_spv), DfBindings(false), 64, 1) &&
        MakePass(&passes_[uint32_t(Stage::kPatch)], patch_code, patch_bytes, DfBindings(false, true), 64, sets, 0) &&
        (!use_quad_ || MakePass(&passes_[uint32_t(Stage::kPatch1)], patch_code, patch_bytes, DfBindings(false, true), 64, sets, 1)) &&
        MakePass(&passes_[uint32_t(Stage::kDense)], dense_code, dense_bytes, DfBindings(false), 64, sets, 0, dense_opts) &&
        MakePass(&passes_[uint32_t(Stage::kDense1)], dense_code, dense_bytes, DfBindings(false), 64, sets, 1, dense_opts) &&
        MakePass(&passes_[uint32_t(Stage::kFinal)], final_code, final_bytes, DfBindings(true, true), 64, frame_contexts_, 0, final_opts) &&
        MakePass(&passes_[uint32_t(Stage::kClean)], clean_code, clean_bytes, DfBindings(true, true), 64, pictures * frame_contexts_, 0, CleanOpts()) &&
        (!merge_ || MakePass(&passes_[uint32_t(Stage::kFinalAll)], nullptr, 0, AllBindings(), 64, frame_contexts_)) &&
        MakePass(&passes_[uint32_t(Stage::kCList)], clist_code, clist_bytes, DfBindings(false, true), 64, 1, 0, WideList()) &&
        MakePass(&passes_[uint32_t(Stage::kCut)], zerofg_df_cut_spv, sizeof(zerofg_df_cut_spv), DfBindings(false, true), 64, sets) &&
        MakePass(&passes_[uint32_t(Stage::kCam)], cam_code, cam_bytes, DfBindings(false, true), 64, sets) &&
        MakePass(&passes_[uint32_t(Stage::kHalo)], zerofg_df_halo_spv, sizeof(zerofg_df_halo_spv), DfBindings(false, true), 64, frame_contexts_) &&
        (!repair_ || (MakePass(&passes_[uint32_t(Stage::kFill)], zerofg_df_fill_spv, sizeof(zerofg_df_fill_spv), DfBindings(false), 64, 1) &&
                      MakePass(&passes_[uint32_t(Stage::kVote)], zerofg_df_vote_spv, sizeof(zerofg_df_vote_spv), DfBindings(false), 64, 1) &&
                      MakePass(&passes_[uint32_t(Stage::kEnds)], zerofg_df_ends_spv, sizeof(zerofg_df_ends_spv), DfBindings(false), 64, 1))) &&
        (!FineLook() || (MakePass(&passes_[uint32_t(Stage::kFine)], fine_code, fine_bytes, DfBindings(false), 64, sets, 0) &&
                         MakePass(&passes_[uint32_t(Stage::kFine1)], fine_code, fine_bytes, DfBindings(false), 64, sets, 1)))
#ifdef ZFG_DF_ALT_PASS
        && MakePass(&passes_[uint32_t(Stage::kAlt)], zerofg_df_alt_spv, sizeof(zerofg_df_alt_spv), DfBindings(false), 64, 1)
#endif
        ;
    P(Stage::kCrop).stride = 2;
    P(Stage::kDown).stride = sets;
    if (retain_pyramid_) P(Stage::kDownB).stride = sets;
    P(Stage::kFinal).stride = P(Stage::kHalo).stride = P(Stage::kFinalAll).stride = 1;
    P(Stage::kClean).stride = pictures;
    return ok ? Status::kSuccess : Status::kVulkanError;
  }

  // ---- descriptors -------------------------------------------------------------------------------------------------------------------------
  Pass& P(Stage stage) { return passes_[uint32_t(stage)]; }
  uint32_t Copy(Stage stage, uint32_t set) { return set + P(stage).stride * slot_; }

  void BindBuffer(Stage stage, uint32_t set, uint32_t binding, const OwnedBuffer& buffer, VkDeviceSize offset = 0) {
    VkDescriptorBufferInfo info{buffer.buffer(), offset, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = P(stage).sets[set];
    write.dstBinding = Place(stage, binding);
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    dispatch_.update_descriptor_sets(vulkan_.device, 1, &write, 0, nullptr);
  }

  void BindSampled(Stage stage, uint32_t set, uint32_t binding, VkImageView view, VkImageLayout layout) {
    VkDescriptorImageInfo info{sampler_, view, layout};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = P(stage).sets[set];
    write.dstBinding = Place(stage, binding);
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &info;
    dispatch_.update_descriptor_sets(vulkan_.device, 1, &write, 0, nullptr);
  }

  void BindStorageImage(Stage stage, uint32_t set, uint32_t binding, VkImageView view) {
    VkDescriptorImageInfo info{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = P(stage).sets[set];
    write.dstBinding = Place(stage, binding);
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &info;
    dispatch_.update_descriptor_sets(vulkan_.device, 1, &write, 0, nullptr);
  }

  void QueueSampled(Stage stage, uint32_t set, uint32_t binding, VkImageView view, VkImageLayout layout,
                    std::vector<VkDescriptorImageInfo>& infos, std::vector<VkWriteDescriptorSet>& writes) {
    infos.push_back({sampler_, view, layout});
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = P(stage).sets[set];
    write.dstBinding = Place(stage, binding);
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &infos.back();
    writes.push_back(write);
  }

  void QueueStorageImage(Stage stage, uint32_t set, uint32_t binding, VkImageView view,
                         std::vector<VkDescriptorImageInfo>& infos, std::vector<VkWriteDescriptorSet>& writes) {
    infos.push_back({VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL});
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = P(stage).sets[set];
    write.dstBinding = Place(stage, binding);
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &infos.back();
    writes.push_back(write);
  }

  // Everything but the Reals and the output, for every set of every df pass: set l binds level l's textures (the pyramid pass, its finer
  // level's) and level l's storage views. The internal images stay in GENERAL (written and sampled).
  void BindStaticDescriptors() {
    const VkImageLayout general = VK_IMAGE_LAYOUT_GENERAL;
    for (Stage stage : {Stage::kDown, Stage::kDownB, Stage::kUp, Stage::kPatch, Stage::kPatch1, Stage::kDense, Stage::kDense1, Stage::kFinal, Stage::kFinalAll, Stage::kClean, Stage::kCList, Stage::kCut, Stage::kCam, Stage::kHalo, Stage::kAlt, Stage::kFill, Stage::kVote, Stage::kFine, Stage::kFine1, Stage::kEnds}) {
      const uint32_t per_copy = P(stage).stride ? P(stage).stride : uint32_t(P(stage).sets.size());
      for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) {
        // Binding 1 is the legacy FP32 pyramid. Down uses textures (pc.c.x = 1 or 2)
        // and never writes the legacy copy (opts 0 or 2). FinalOpts also selects textures.
        for (uint32_t binding : {0u, 1u, 4u, 5u, 6u, 7u, 8u}) BindBuffer(stage, set, binding, dummy_);
        BindBuffer(stage, set, 2, flow_);
        BindBuffer(stage, set, 3, patch_flow_);
        BindBuffer(stage, set, 19, middle_);
        const uint32_t entry = stage == Stage::kClean ? 0u : set % per_copy;
        const bool oriented = retain_pyramid_ && PyramidStage(stage);
        const uint32_t one = oriented ? entry % uint32_t(levels_.size()) : entry;
        const uint32_t a_bank = oriented ? entry / uint32_t(levels_.size()) : 0u;
        const uint32_t level = std::max(one, 1u);
        const uint32_t in = stage == Stage::kDown || stage == Stage::kDownB ? one - (one > 0 ? 1 : 0) : level;
        BindSampled(stage, set, 9, PyramidBank(a_bank, in).view(), general);
        BindSampled(stage, set, 10, PyramidBank(1u - a_bank, in).view(), general);
        BindStorageImage(stage, set, 11, PyramidBank(a_bank, level).view());
        BindStorageImage(stage, set, 12, PyramidBank(1u - a_bank, level).view());
        // The repair goes through images of its own and comes back: everything after it reads the flow where it always was.
        const OwnedImage* read = stage == Stage::kVote ? fill_image_ : flow_image_;
        const OwnedImage* write = stage == Stage::kFill ? fill_image_ : flow_image_;
        BindSampled(stage, set, 15, read[0].view(), general);
        BindSampled(stage, set, 16, read[1].view(), general);
        BindStorageImage(stage, set, 17, write[0].view());
        BindStorageImage(stage, set, 18, write[1].view());
        // The Reals' bindings get valid placeholders until the first Interpolate writes them (passes that never read them keep these).
        BindSampled(stage, set, 13, PyramidBank(a_bank, level).view(), general);
        BindSampled(stage, set, 14, PyramidBank(1u - a_bank, level).view(), general);
      }
    }
    for (Stage stage : {Stage::kFinal, Stage::kFinalAll, Stage::kClean, Stage::kCList, Stage::kHalo})
      for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set)
        BindBuffer(stage, set, 25, clean_, stage == Stage::kClean ? VkDeviceSize(set % P(stage).stride) * PictureBytes() : 0);   // each picture's own counts and list
    // 1.2.1: the halo disguise's decisions, written by df_halo and read by the cleanup (binding 4, the lab's scratch).
    for (Stage stage : {Stage::kClean, Stage::kHalo})
      for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindBuffer(stage, set, 4, halo_);
#ifdef ZFG_DF_ALT_PASS
    // Lab EDGE_CAND 6: the background's alternative motion per flow texel, written by df_alt and read by the final pass (binding 4).
    for (Stage stage : {Stage::kAlt, Stage::kFinal})
      for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindBuffer(stage, set, 4, alt_);
#endif
    for (Stage stage : {Stage::kCut, Stage::kCam, Stage::kPatch, Stage::kPatch1})
      for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindBuffer(stage, set, 25, clean_);
    // RZ+ HUD hold: each pixel's run of pairs (shaders/df/df_final.comp, acc[]); the dummy elsewhere.
    if (PerPixelHud())
      for (uint32_t set = 0; set < uint32_t(P(Stage::kFinal).sets.size()); ++set) BindBuffer(Stage::kFinal, set, 5, hud_runs_);
    // The HUD rule's cells are made by the pyramid's first level (df_down.comp) into binding 7.
    if (HudCells())
      for (Stage stage : {Stage::kDown, Stage::kDownB})
        for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindBuffer(stage, set, 7, rule_cells_);
    // The blend, fused into the final pass's and the cleanup's stores, reads the cells' weights in binding 7 too; the repair's vote keeps its own words there.
    if (HudBlendWord() != 0)
      for (Stage stage : {Stage::kFinal, Stage::kFinalAll, Stage::kClean, Stage::kVote})
        for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindBuffer(stage, set, 7, rule_cells_);
    // The HUD rule's exclusion: the patch search and the camera read the cells' weights in binding 7 (the lab's density, the dummy here).
    if (HudExcludeWord() != 0)
      for (Stage stage : {Stage::kPatch, Stage::kPatch1, Stage::kCam, Stage::kDense, Stage::kDense1, Stage::kFine, Stage::kFine1})
        for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindBuffer(stage, set, 7, rule_cells_);
    // The fine look starts from what the last pair's repair said on its B, too.
    for (Stage stage : {Stage::kFine, Stage::kFine1})
      for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindSampled(stage, set, 14, fill_image_[1].view(), general);
    for (Stage stage : {Stage::kFinal, Stage::kFinalAll, Stage::kClean})
      for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindStorageImage(stage, set, 20, fallback_output_.view());
    // What the repair's clean-up blurs: the final pass writes it in the place of the pyramid's level, the clean-up reads it there. An image, for the
    // Adreno packs what it writes to one: as a buffer it was a tenth of the final pass.
    if (repair_) {
      for (Stage stage : {Stage::kFinal, Stage::kFinalAll})
        for (uint32_t set = 0; set < uint32_t(P(stage).sets.size()); ++set) BindStorageImage(stage, set, 11, middle_image_.view());
      for (uint32_t set = 0; set < uint32_t(P(Stage::kClean).sets.size()); ++set) BindSampled(Stage::kClean, set, 9, middle_image_.view(), general);
    }
  }

  // ---- recording ---------------------------------------------------------------------------------------------------------------------------
  void MemoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                     VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    dispatch_.cmd_pipeline_barrier_2(cmd, &dependency);
  }

  // Between two compute passes: the broad SHADER_WRITE as the source (the storage-only bit leaves some drivers' writes unordered; the
  // laboratory found it twice on the AMD Windows driver, the second time in this very generator's patch search).
  void ComputeBarrier(VkCommandBuffer cmd) {
    MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
  }

  void ImageBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout, VkImageLayout new_layout,
                    VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                    VkAccessFlags2 dst_access) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    dispatch_.cmd_pipeline_barrier_2(cmd, &dependency);
  }

  void Dispatch(VkCommandBuffer cmd, Stage stage, uint32_t set, const void* push, uint32_t push_bytes, uint32_t gx, uint32_t gy,
                uint32_t gz = 1, VkPipeline picture_pipeline = VK_NULL_HANDLE) {
    Pass& pass = P(stage);
    dispatch_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, picture_pipeline ? picture_pipeline : pass.pipeline);
    dispatch_.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.layout, 0, 1, &pass.sets[set + pass.stride * slot_], 0, nullptr);
    if (push_bytes) dispatch_.cmd_push_constants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    dispatch_.cmd_dispatch(cmd, std::max(1u, gx), std::max(1u, gy), gz);
#ifdef ZFG_DF_PROFILE
    ProfMark(cmd, uint8_t(stage == Stage::kFinalAll ? Stage::kFinal : stage));
#endif
  }

  void RecordCrop(VkCommandBuffer cmd, const ActiveRect& rect) {
    const VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    struct CropPush {
      int32_t origin[2], extent[2], picture[2];
    } push{{int32_t(rect.x), int32_t(rect.y)}, {int32_t(width_), int32_t(height_)}, {int32_t(width_), int32_t(height_)}};
    static_assert(sizeof(CropPush) == 24);
    for (uint32_t s = 0; s < 2; ++s) {
      ImageBarrier(cmd, tight_[s].image(), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
                   kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      Dispatch(cmd, Stage::kCrop, s, &push, sizeof(push), Groups(width_, 8), Groups(height_, 8));
      ImageBarrier(cmd, tight_[s].image(), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute,
                   VK_ACCESS_2_SHADER_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
  }

  // CleanBuf has a 16-word header followed by one flag per tile, then the list.
  static constexpr VkDeviceSize kHeaderBytes = 16 * sizeof(uint32_t);
  VkDeviceSize TileFlagBytes() const {
    return VkDeviceSize(Groups(PictureW(), 16)) * Groups(PictureH(), 16) * sizeof(uint32_t);
  }
  // The clean-up's words after the header: one a tile (the marks), then the list, one more a tile; the repair's list has four a tile, from a whole
  // vector on (df_clist_r.comp).
  uint32_t TileWords() const {
    const uint32_t tiles = Groups(PictureW(), 16) * Groups(PictureH(), 16);
    return repair_ ? 4 * (Groups(tiles, 4) + tiles) : 2 * tiles;
  }

  // The repair's clean-up words are there once for each picture that one record can make (the final pass marks them all before the first clean-up): a picture's
  // start at a multiple of 256 bytes, where any device lets a descriptor begin.
  VkDeviceSize PictureBytes() const { return (kHeaderBytes + VkDeviceSize(TileWords()) * sizeof(uint32_t) + 255) & ~VkDeviceSize(255); }

  // The flow unless this is another phase of the pair just recorded, then the picture (RC6: only the flow).
  void RecordFrame(VkCommandBuffer cmd, const Image* output_or_null, bool write_direct, bool flow) {
    if (flow) RecordFlowPart(cmd, output_or_null != nullptr);
    if (output_or_null) RecordPicturePart(cmd, *output_or_null, write_direct, flow);
  }

  // The pyramid and the flow: once per pair.
  void RecordFlowPart(VkCommandBuffer cmd, bool picture) {
    const VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    // Normally every internal image is rewritten. On a cache hit, A is the exact
    // former B and stays GENERAL; only the other pyramid bank is discarded.
    std::vector<VkImage> internal;
    for (size_t l = 0; l < levels_.size(); ++l) {
      if (!pyramid_reuse_ || pyramid_a_ != 0) internal.push_back(pyr_a_[l].image());
      if (!pyramid_reuse_ || pyramid_a_ != 1) internal.push_back(pyr_b_[l].image());
    }
    for (VkImage image : internal) {
      ImageBarrier(cmd, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, kCompute,
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    // The search starts from the last pair's flow, and the repair from what it said then: with a last pair these images keep what they hold.
    const auto carry = [&](const OwnedImage& image, bool holds) {
      ImageBarrier(cmd, image.image(), holds ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, kCompute,
                   holds ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : VK_ACCESS_2_NONE, kCompute,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    };
    repaired_last_ = repaired_last_ && have_last_;
    for (const OwnedImage& image : flow_image_) carry(image, have_last_);
    if (repair_)
      for (const OwnedImage& image : fill_image_) carry(image, repaired_last_);

    // RZ+ HUD rule, first: its cells come out of the pyramid's first level (df_down.comp; the owner, 2026-12-08: replace a pass, do not add
    // one), their runs advancing once per pair, before the camera and the patch search. Once: the runs at 0 and the rule's numbers; in the repair, nothing
    // that has stood anywhere yet.
    if (HudRule() && !rule_cells_zeroed_) {
      const VkDeviceSize numbers = VkDeviceSize(3) * RuleCellsW() * RuleCellsH() * 4;
      dispatch_.cmd_fill_buffer(cmd, rule_cells_.buffer(), 0, HudCells() ? numbers : VK_WHOLE_SIZE, 0);
      for (int k = 0; HudCells() && k < 8; ++k) {
        uint32_t bits;
        std::memcpy(&bits, &hud_params_[size_t(k)], sizeof(bits));
        dispatch_.cmd_fill_buffer(cmd, rule_cells_.buffer(), numbers + VkDeviceSize(k) * 4, 4, bits);
      }
      MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
      rule_cells_zeroed_ = true;
    }
    // The pyramid: level 1 from the Reals (mode 2), each coarser level from the one above (mode 1, four bilinear fetches).
    for (size_t l = 1; l < levels_.size(); ++l) {
      const Level& c = levels_[l];
      const Level& f = levels_[l - 1];
      Push q;
      q.a[0] = int32_t(c.w); q.a[1] = int32_t(c.h);
      q.b[0] = int32_t(f.w); q.b[1] = int32_t(f.h);
      q.c[0] = l == 1 ? 2 : 1;
      if (l == 1 && HudCells() && rule_pair_ % kHudEvery == 0)   // the HUD rule's cells (df_down.comp)
        q.c[1] = int32_t(RuleCellsW() | (RuleCellsH() << 16) | (kHudEvery << 28));
      Dispatch(cmd, pyramid_reuse_ ? Stage::kDownB : Stage::kDown, PyramidSet(uint32_t(l)), &q, sizeof(q), Groups(c.w, 8), Groups(c.h, 8));
      ComputeBarrier(cmd);
    }
    if (HudCells()) ++rule_pair_;
    // Coarse to fine: the starting flow, the patch search and the densification, both directions at once.
    const int top = int(levels_.size()) - 1;
    // The patch search binds the camera header even in a DenseFlowSource
    // picture without camera estimation. Clear before that compute read,
    // never after it. A flow-only request needs no picture cleanup.
    if (product_ || (picture && kBaseClean)) {
      dispatch_.cmd_fill_buffer(cmd, clean_.buffer(), 0, kHeaderBytes + TileFlagBytes(), 0);
      for (uint32_t k = 1; k < together_.count; ++k) dispatch_.cmd_fill_buffer(cmd, clean_.buffer(), k * PictureBytes(), kHeaderBytes + TileFlagBytes(), 0);
      if (PerPixelHud() && !hud_runs_zeroed_) {
        dispatch_.cmd_fill_buffer(cmd, hud_runs_.buffer(), 0, VK_WHOLE_SIZE, 0);
        hud_runs_zeroed_ = true;
      }
      MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    }
    if (product_) {
      Push cam;
      cam.a[0] = int32_t(levels_[size_t(top)].w); cam.a[1] = int32_t(levels_[size_t(top)].h);
      cam.a[2] = HudExcludeWord(); cam.a[3] = 1 << top;   // the HUD rule's exclusion (0: off)
      Dispatch(cmd, Stage::kCam, PyramidSet(uint32_t(top)), &cam, sizeof(cam), uint32_t(kCameraShifts), 1);
      ComputeBarrier(cmd);
    }
    for (int l = top; l >= int(finest_); --l) {
      const Level& L = levels_[size_t(l)];
      Push up;
      up.a[0] = int32_t(L.w); up.a[1] = int32_t(L.h); up.a[2] = L.flow0; up.a[3] = L.flow1;
      if (l < top) {
        const Level& C = levels_[size_t(l + 1)];
        up.b[0] = int32_t(C.w); up.b[1] = int32_t(C.h); up.b[2] = C.flow0; up.b[3] = C.flow1;
      }
      up.c[0] = l == top ? 1 : 0;
      const bool reads_up = repair_;   // the repair's search reads the coarser level's flow itself (df_patch_r.comp)
      if (!reads_up) {
        Dispatch(cmd, Stage::kUp, 0, &up, sizeof(up), Groups(L.w, 8), Groups(L.h, 8));
        ComputeBarrier(cmd);
      }
      Push patch;
      patch.a[0] = int32_t(L.w); patch.a[1] = int32_t(L.h);
      patch.a[2] = HudExcludeWord(); patch.a[3] = 1 << l;   // the HUD rule's exclusion (0: off)
      patch.b[0] = int32_t(L.nx); patch.b[1] = int32_t(L.ny); patch.b[2] = !reads_up ? L.flow0 : l < top ? up.b[2] : -1; patch.b[3] = kPatch;
      patch.c[0] = kStride; patch.c[1] = product_ ? kProductIterations : kIterations; patch.c[2] = 1;
      if (starts_ && l <= int(finest_) + kStartLevels) {
        patch.p[0] = 1.0f;
        patch.p[1] = have_last_ ? 1.0f : 0.0f;
        patch.p[2] = float(L.w) / float(levels_[finest_].w);
        patch.p[3] = kStartShare;
      } else if (product_) {
        patch.p[2] = float(L.w) / float(levels_[finest_].w);   // Motion R.A.N.G.E.'s level range (ZFG_DF_PROP_MINREL / MAXREL)
        patch.p[3] = kStartShare;   // RZ+: the camera is the only other start on this level
      }
      // RZ+: the camera's shift (in the coarsest level's pixels) only above the three finest levels: on them a wall the camera explains
      // carried a thin wire in front of it (raycaster wires -1.6 dB); the coarse levels keep its reach (canonical_extreme +1.7).
      if (product_ && l > int(finest_) + kCameraFineLevels) patch.c[3] = int32_t(levels_[size_t(top)].w);
      if (use_quad_) {
        const uint32_t gx = group_lanes_ ? L.nx : (L.nx * L.ny + 7) / 8, gy = group_lanes_ ? L.ny : 1;
        Dispatch(cmd, Stage::kPatch, PyramidSet(uint32_t(l)), &patch, sizeof(patch), gx, gy);
        Dispatch(cmd, Stage::kPatch1, PyramidSet(uint32_t(l)), &patch, sizeof(patch), gx, gy);
      } else {
        Dispatch(cmd, Stage::kPatch, PyramidSet(uint32_t(l)), &patch, sizeof(patch), L.nx, L.ny, 2);
      }
      ComputeBarrier(cmd);
      Push dense;
      dense.a[0] = int32_t(L.w); dense.a[1] = int32_t(L.h);
      dense.b[0] = int32_t(L.nx); dense.b[1] = int32_t(L.ny); dense.b[2] = L.flow0; dense.b[3] = kPatch;
      dense.c[0] = kStride; dense.c[1] = l == int(finest_) ? 1 : 0; dense.c[2] = 1;
      // The HUD rule's still layer (ZFG_DF_HUD_ZERO): on the finest level the held pixels' vectors go to zero (df_dense.comp).
      if (l == int(finest_) && kHudZero && HudExcludeWord() != 0) {
        const int32_t word = HudExcludeWord();
        std::memcpy(&dense.p[0], &word, sizeof(word));
        dense.p[1] = float(1 << l);
      }
      Dispatch(cmd, Stage::kDense, PyramidSet(uint32_t(l)), &dense, sizeof(dense), Groups(L.w, 8), Groups(L.h, 8));
      Dispatch(cmd, Stage::kDense1, PyramidSet(uint32_t(l)), &dense, sizeof(dense), Groups(L.w, 8), Groups(L.h, 8));
#if defined(ZFG_DF_ALT_PASS) && defined(ZFG_DF_ALT_PATCH)
      // Lab ALT_PATCH: the alternative motions from the finest patch flows, beside the dense passes (no barrier of its own).
      if (l == int(finest_) && product_) {
        Push alt;
        const uint32_t gw = Groups(L.w, ZFG_DF_ALT_STEP), gh = Groups(L.h, ZFG_DF_ALT_STEP);
        alt.a[0] = int32_t(gw); alt.a[1] = int32_t(gh); alt.a[2] = (1 << finest_) * int32_t(PictureW() / width_);
        alt.b[0] = int32_t(L.nx); alt.b[1] = int32_t(L.ny);
        Dispatch(cmd, Stage::kAlt, 0, &alt, sizeof(alt), Groups(gw, 8), Groups(gh, 8));
      }
#endif
      ComputeBarrier(cmd);
    }
    // The fine look (df_fine.comp): where the finest level's patches match badly, one of a quarter their area, on the next finer level.
    if (FineLook() && finest_ > 1) {
      const Level& F = levels_[finest_];
      const Level& half = levels_[finest_ - 1];
      Push fine;
      fine.a[0] = int32_t(half.w); fine.a[1] = int32_t(half.h);
      fine.b[0] = int32_t(F.nx); fine.b[1] = int32_t(F.ny); fine.b[2] = int32_t(Groups(F.w, 4)); fine.b[3] = int32_t(Groups(F.h, 4));
      fine.c[2] = repaired_last_ ? 1 : 0;
      const uint32_t waves = Groups(F.w, 16) * Groups(F.h, 8);
      Dispatch(cmd, Stage::kFine, PyramidSet(finest_ - 1), &fine, sizeof(fine), waves, 1);
      Dispatch(cmd, Stage::kFine1, PyramidSet(finest_ - 1), &fine, sizeof(fine), waves, 1);
      ComputeBarrier(cmd);
    }

    have_last_ = true;
    if (!picture) repaired_last_ = false;   // no repair follows: its images stay with an older pair
  }

  // The picture at the record's phase from the pair's flow: once per generated frame.
  // `first`: the pair's first picture (its flow was recorded with it): only then do we decide cuts and advance the HUD runs.
  void RecordPicturePart(VkCommandBuffer cmd, const Image& output, bool write_direct, bool first) {
    const VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    // The output (or the internal image that is blitted to it): the final pass writes it, the cleanup goes back over the tiles with a doubt within reach.
    VkImage target = write_direct ? output.image : fallback_output_.image();
    if (write_direct) {
      for (uint32_t k = 0; k < std::max(1u, together_.count); ++k) {
        const Image& one = k ? together_.outputs[k] : output;
        ImageBarrier(cmd, one.image, one.layout, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      }
    } else {
      ImageBarrier(cmd, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, kCompute,
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }
    // The final pass writes every pixel; the cleanup then redoes the tiles with a doubt. Zero's base without it (kBaseClean) records neither
    // the tile list nor the cleanup: the doubt marks the final pass still sets go nowhere.
    const bool cleanup = product_ || kBaseClean;
    if (cleanup && !first) {
      if (product_) {
        // Preserve the pair's cut at word 14 on later phases. Reset only
        // the indirect arguments, count and tile flags for each picture.
        dispatch_.cmd_fill_buffer(cmd, clean_.buffer(), 0, 5 * sizeof(uint32_t), 0);
        dispatch_.cmd_fill_buffer(cmd, clean_.buffer(), kHeaderBytes, TileFlagBytes(), 0);
        for (uint32_t k = 1; k < together_.count; ++k) dispatch_.cmd_fill_buffer(cmd, clean_.buffer(), k * PictureBytes(), kHeaderBytes + TileFlagBytes(), 0);
      } else {
        dispatch_.cmd_fill_buffer(cmd, clean_.buffer(), 0, kHeaderBytes + TileFlagBytes(), 0);
      }
      MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    }
    if (product_ && first) {
      uint32_t level = uint32_t(levels_.size()) - 1;
      for (uint32_t k = 1; k < uint32_t(levels_.size()); ++k) {
        if (levels_[k].w <= kCutLevelWidth) {
          level = k;
          break;
        }
      }
      Push cut;
      cut.a[0] = int32_t(levels_[level].w); cut.a[1] = int32_t(levels_[level].h);
      cut.b[1] = int32_t(levels_[finest_].w);   // the finest flow is in its level's pixels
      Dispatch(cmd, Stage::kCut, PyramidSet(level), &cut, sizeof(cut), Groups(levels_[level].w, 8), Groups(levels_[level].h, 8));
#if defined(ZFG_DF_ALT_PASS) && !defined(ZFG_DF_ALT_PATCH)
      // Lab EDGE_CAND 6: the alternative motions beside the cut's first dispatch (both read only the pair's flow and pyramid), sharing its
      // barrier: a pass of its own cost its barrier (~0.13 ms on the 840) more than its work. Once per pair.
      const Level& F = levels_[finest_];
      Push alt;
      const uint32_t gw = Groups(F.w, ZFG_DF_ALT_STEP), gh = Groups(F.h, ZFG_DF_ALT_STEP);
      alt.a[0] = int32_t(gw); alt.a[1] = int32_t(gh); alt.a[2] = (1 << finest_) * int32_t(PictureW() / width_);
      Dispatch(cmd, Stage::kAlt, 0, &alt, sizeof(alt), Groups(gw, 8), Groups(gh, 8));
#endif
      // The repair in two steps beside the cut's two (neither reads what the other writes), so it brings no barrier of its own.
      Push repair;
      const uint32_t rx = Groups(levels_[finest_].w, 8), ry = Groups(levels_[finest_].h, 8);
      repair.a[0] = int32_t(levels_[finest_].w); repair.a[1] = int32_t(levels_[finest_].h);
      repair.a[2] = (1 << finest_) * int32_t(PictureW() / width_);
      repair.c[0] = int32_t(pyramid_a_);   // the vote reads the pyramid's first level from a set that does not change: which Real is in it
      repair.c[2] = repaired_last_ ? 1 : 0;
      repair.c[3] = HudBlendWord();   // is the HUD held: what stands still on the screen is not the world's to move
      if (repair_) Dispatch(cmd, Stage::kFill, 0, &repair, sizeof(repair), rx, ry);
      ComputeBarrier(cmd);
      cut.a[2] = 1;
      Dispatch(cmd, Stage::kCut, PyramidSet(level), &cut, sizeof(cut), 1, 1);
      if (repair_) Dispatch(cmd, Stage::kVote, 0, &repair, sizeof(repair), rx, ry);
      repaired_last_ = repair_;
      ComputeBarrier(cmd);
      if (repair_) {   // where two motions meet, once for all the pair's pictures
        repair.b[0] = int32_t(flow_vectors_);
        Dispatch(cmd, Stage::kEnds, 0, &repair, sizeof(repair), rx, ry);
        ComputeBarrier(cmd);
      }
    }
    // The middle picture (the texture form, the sharp colour, the compact words for the cleanup).
    const Level& F = levels_[finest_];
    Push fin;
    // A larger picture than the flow's Reals: the same flow, its vectors that much longer, and the loop's limit with them.
    const int picture_scale = int(PictureW() / width_);
    fin.a[0] = int32_t(PictureW()); fin.a[1] = int32_t(PictureH()); fin.a[2] = 1; fin.a[3] = (1 << finest_) * picture_scale;
    fin.b[0] = int32_t(F.w); fin.b[1] = int32_t(F.h); fin.b[2] = F.flow0; fin.b[3] = F.flow1;
    if (repair_) {
      fin.b[2] = int32_t(flow_vectors_);                            // where two motions meet (df_ends.comp)
      fin.c[0] = int32_t(pyramid_a_) | (picture_scale << 1);        // its sharpness: which bank of the pyramid is A's, and the pyramid's scale
    }
    fin.c[1] = kStillBar;
    // RZ+ HUD hold: the pair's stamp (from 1), and on its first picture the runs advance.
    if (product_ && first) ++hud_pair_;
    fin.c[2] = product_ ? int32_t((hud_pair_ << 1) | (first ? 1u : 0u)) : 0;
    fin.c[3] = HudBlendWord();   // the HUD rule's blend at the store (0: none; the shader reads nothing else here)
    fin.p[0] = 0.0f;  /* free: the warps are weighted by time alone (F0) */ fin.p[1] = kDisagreement; fin.p[2] = product_ ? kLoopAt640 * float(width_) / 640.0f : kLoop * float(picture_scale); fin.p[3] = Phased() || (repair_ && !WavesCount()) ? phase_ : 1.0f;
    VkPipeline final_pipeline = Phased() ? P(Stage::kFinal).phase_pipeline : P(Stage::kFinal).pipeline;
    VkPipeline clean_pipeline = P(Stage::kClean).pipeline;
#ifdef ZFG_DF_DIRECT_RGBA8
    if (write_direct && output_format_ == VK_FORMAT_R8G8B8A8_UNORM) {
      final_pipeline = Phased() ? rgba8_phase_ : rgba8_final_;
      clean_pipeline = rgba8_clean_;
    }
#endif
    const uint32_t pictures = std::max(1u, together_.count);
    for (uint32_t k = 0; repair_ && k < pictures; ++k)
      ImageBarrier(cmd, k ? middle_more_[k - 1].image() : middle_image_.image(), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, kCompute, VK_ACCESS_2_NONE, kCompute,
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    if (together_.count) {
      fin.a[2] = int32_t(PictureBytes() / sizeof(uint32_t));
      fin.p[3] = together_.phases[0];
      fin.p[0] = together_.phases[1];
      if (pictures > 2) std::memcpy(&fin.c[1], &together_.phases[2], sizeof(float));
      final_pipeline = AllPipeline();
    }
    Dispatch(cmd, together_.count ? Stage::kFinalAll : Stage::kFinal, 0, &fin, sizeof(fin), Groups(PictureW(), 8), Groups(PictureH(), 8), 1, final_pipeline);
    ComputeBarrier(cmd);

    Push tiles;
    tiles.a[0] = int32_t(PictureW()); tiles.a[1] = int32_t(PictureH());
    tiles.p[0] = kCleanLow;   // the repair's list takes the tiles where the clean-up would act
    if (repair_) tiles.a[2] = int32_t(PictureBytes() / sizeof(uint32_t));
    if (cleanup) Dispatch(cmd, Stage::kCList, 0, &tiles, sizeof(tiles), Groups(Groups(PictureW(), 16), 8), Groups(Groups(PictureH(), 16), 8), pictures);
    if (cleanup && (ProductOpts() & 1) == 0) {
      ComputeBarrier(cmd);
      tiles.a[2] = 1;
      Dispatch(cmd, Stage::kCList, 0, &tiles, sizeof(tiles), 1, 1);
    }
    // 1.2.1: the halo disguise's decision per 4 x 4 block of the listed tiles (the tile flags the final pass wrote), before the cleanup reads it.
    const int32_t phase_milli = int32_t(std::lround(1000.0f * (Phased() ? phase_ : 0.5f)));
    if (cleanup && (ProductOpts() & 512) != 0) {
      Push halo;
      halo.a[0] = int32_t(PictureW()); halo.a[1] = int32_t(PictureH());
      halo.b[0] = fin.a[3]; halo.b[1] = phase_milli;
      Dispatch(cmd, Stage::kHalo, 0, &halo, sizeof(halo), Groups(Groups(PictureW(), 4), 8), Groups(Groups(PictureH(), 4), 8));
    }
    if (cleanup) {
      MemoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | kCompute,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    }
    Push clean;
    clean.a[0] = int32_t(PictureW()); clean.a[1] = int32_t(PictureH()); clean.a[2] = 1;
    clean.p[0] = kCleanLow; clean.p[1] = kCleanHigh;
    clean.b[0] = fin.a[3];                                                    // the flow's scale, as the final pass reads it
    clean.b[1] = phase_milli;                                                 // the output's time between A and B
    clean.b[2] = fin.b[0]; clean.b[3] = fin.b[1];                             // the flow's size
    clean.c[0] = HudBlendWord();                                              // the HUD rule's blend at the store
    for (uint32_t k = 0; cleanup && k < pictures; ++k) {   // each picture's own: none reads what another writes
      Pass& pass = P(Stage::kClean);
      dispatch_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, clean_pipeline);
      dispatch_.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.layout, 0, 1, &pass.sets[Copy(Stage::kClean, k)], 0, nullptr);
      dispatch_.cmd_push_constants(cmd, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clean), &clean);
#ifdef ZFG_DF_PROFILE
      if (prof_begin_query_) prof_begin_query_(cmd, prof_count_pool_, slot_ % kProfSlots, 0);
#endif
      if (grid_cleanup_)
        dispatch_.cmd_dispatch(cmd, Groups(PictureW(), 16), Groups(PictureH(), 16), 1);
      else
        cmd_dispatch_indirect_(cmd, clean_.buffer(), k * PictureBytes());
#ifdef ZFG_DF_PROFILE
      if (prof_begin_query_) prof_end_query_(cmd, prof_count_pool_, slot_ % kProfSlots);
      ProfMark(cmd, uint8_t(Stage::kClean));
#endif
    }
    if (write_direct) {
      for (uint32_t k = 0; k < pictures; ++k) {
        const Image& one = k ? together_.outputs[k] : output;
        ImageBarrier(cmd, one.image, VK_IMAGE_LAYOUT_GENERAL, one.layout, kCompute, VK_ACCESS_2_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
      }
    } else {
      ImageBarrier(cmd, fallback_output_.image(), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, kCompute,
                   VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
      ImageBarrier(cmd, output.image, output.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
      VkImageBlit blit{};
      blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      blit.srcSubresource.layerCount = 1;
      blit.srcOffsets[1] = {int32_t(PictureW()), int32_t(PictureH()), 1};
      blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      blit.dstSubresource.layerCount = 1;
      blit.dstOffsets[1] = blit.srcOffsets[1];
      dispatch_.cmd_blit_image(cmd, fallback_output_.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
      ImageBarrier(cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, output.layout, VK_PIPELINE_STAGE_2_BLIT_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
  }

  // ---- teardown ----------------------------------------------------------------------------------------------------------------------------
  void DestroyPass(Pass* pass) {
    if (pass->pool != VK_NULL_HANDLE) dispatch_.destroy_descriptor_pool(vulkan_.device, pass->pool, vulkan_.allocator);
    if (pass->pipeline != VK_NULL_HANDLE) dispatch_.destroy_pipeline(vulkan_.device, pass->pipeline, vulkan_.allocator);
    if (pass->phase_pipeline != VK_NULL_HANDLE) dispatch_.destroy_pipeline(vulkan_.device, pass->phase_pipeline, vulkan_.allocator);
    if (pass->layout != VK_NULL_HANDLE) dispatch_.destroy_pipeline_layout(vulkan_.device, pass->layout, vulkan_.allocator);
    if (pass->set_layout != VK_NULL_HANDLE) {
      dispatch_.destroy_descriptor_set_layout(vulkan_.device, pass->set_layout, vulkan_.allocator);
    }
    *pass = {};
  }

  void DestroyWorking() {
#ifdef ZFG_DF_DIRECT_RGBA8
    for (VkPipeline* pipeline : {&rgba8_final_, &rgba8_phase_, &rgba8_clean_}) {
      if (*pipeline) dispatch_.destroy_pipeline(vulkan_.device, *pipeline, vulkan_.allocator);
      *pipeline = VK_NULL_HANDLE;
    }
#endif
#ifdef ZFG_DF_PROFILE
    ProfEnd();
#endif
    initialized_ = false;
    InvalidatePyramidCache();
    if (vulkan_.device == VK_NULL_HANDLE || dispatch_.get_device_proc_addr == nullptr) return;
    for (auto& form : all_pipeline_) {
      for (VkPipeline& pipeline : form) {
        if (pipeline != VK_NULL_HANDLE) dispatch_.destroy_pipeline(vulkan_.device, pipeline, vulkan_.allocator);
        pipeline = VK_NULL_HANDLE;
      }
    }
    for (Pass& pass : passes_) DestroyPass(&pass);
    for (OwnedImage& image : pyr_a_) image.Destroy(vulkan_, dispatch_);
    for (OwnedImage& image : pyr_b_) image.Destroy(vulkan_, dispatch_);
    for (OwnedImage* image : {&flow_image_[0], &flow_image_[1], &fill_image_[0], &fill_image_[1], &middle_image_, &middle_more_[0], &middle_more_[1], &fallback_output_, &tight_[0], &tight_[1]}) {
      image->Destroy(vulkan_, dispatch_);
    }
    for (OwnedBuffer* buffer : {&flow_, &patch_flow_, &middle_, &dummy_, &clean_, &hud_runs_, &halo_, &rule_cells_}) buffer->Destroy(vulkan_, dispatch_);
#ifdef ZFG_DF_ALT_PASS
    alt_.Destroy(vulkan_, dispatch_);
#endif
    if (sampler_ != VK_NULL_HANDLE) dispatch_.destroy_sampler(vulkan_.device, sampler_, vulkan_.allocator);
    sampler_ = VK_NULL_HANDLE;
  }

  VulkanContext vulkan_;
  VulkanDispatch dispatch_;
  Capabilities capabilities_;
  Backend backend_;
  uint32_t finest_ = kFinest;  // the finest solved level (RC6 proposals: 2)
  bool starts_ = false;        // the search's other starts and the agreement test: RC5 and RC7
  VkExtent2D requested_picture_{};
  uint32_t picture_w_ = 0, picture_h_ = 0;  // the picture's size when it is not the flow's Reals' size (RC7)
  bool product_ = false;       // RC5 itself: the flow's grid and the loop's limit follow the resolution
  bool repair_ = false;        // every Interpolator (not the DenseFlowSource): df_fill and df_vote after the solve, and the programs built to read their mark
  bool repaired_last_ = false; // fill_image_ holds the last pair's repair
  bool have_last_ = false;     // the flow images hold last pair's answer
  uint64_t start_sequence_ = 0;  // the B (Image::sequence) of the pair that answer is from; 0 unknown
  bool flow_ready_ = false;    // the last record succeeded: its pyramid, flow and crops can serve another phase of its pair
  float phase_ = 0.5f;         // the record's phase (MFG); the final pass's phase form away from 0.5
  float picture_phase_ = 0.5f;  // SetPicturePhase, for the next RecordPicture / RecordPictureFrom
  bool picture_repeat_ = false, pair_repeat_ = false;
  struct Together {
    const float* phases = nullptr;
    const Image* outputs = nullptr;
    uint32_t count = 0;
  } together_;   // the pictures of the record being made, where it makes several at once (InterpolateAll)
  bool merge_ = false;           // it can: the repair's final pass, on a device that lets a pass write as many images
  VkPipeline all_pipeline_[2][kMostPictures - 1] = {};   // any times; the even ones, built in
  bool retain_pyramid_ = false;  // enabled explicitly by standalone RZ and the RC7 source owner
  struct PyramidIdentity {
    uint64_t sequence = 0;
    uint32_t width = 0, height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    ActiveRect rect{};
  } pyramid_identity_;
  bool pyramid_valid_ = false, pyramid_reuse_ = false;
  uint32_t pyramid_a_ = 0, pyramid_b_ = 1;

  bool initialized_ = false;
  bool use_subgroup_ = false;
  bool use_quad_ = false;
  bool group_lanes_ = false;     // the repair's eight lanes are a group's, not a wave's: Compat, or no shuffle on the device
  bool grid_cleanup_ = false;
  bool direct_output_ = false;
#ifdef ZFG_DF_DIRECT_RGBA8
  VkPipeline rgba8_final_ = VK_NULL_HANDLE, rgba8_phase_ = VK_NULL_HANDLE, rgba8_clean_ = VK_NULL_HANDLE;
#endif
  uint32_t width_ = 0, height_ = 0;
  VkFormatProperties input_caps_{}, output_caps_{};
  VkFormat input_format_ = VK_FORMAT_UNDEFINED;
  VkFormat output_format_ = VK_FORMAT_UNDEFINED;
  std::vector<Level> levels_;
  uint32_t flow_vectors_ = 0, max_patches_ = 1;

  std::array<Pass, size_t(Stage::kCount)> passes_{};
  std::array<OwnedImage, kMaxLevels> pyr_a_, pyr_b_;  // the luma pyramid per level (level 0: a 1 x 1 stand-in)
#ifdef ZFG_DF_ALT_PASS
  OwnedBuffer alt_;                        // lab EDGE_CAND 6: the alternative motion per flow texel (F01, F10)
#endif
  OwnedImage flow_image_[2];               // the finest solved flow per direction (RGBA16F: the flow, the guide luma)
  OwnedImage fill_image_[2];               // the flow between the repair's two steps (repair_)
  OwnedImage middle_image_;                // the repair: the picture as its clean-up reads it, the two bits left for the HUD's share
  OwnedImage middle_more_[kMostPictures - 1];   // and the other pictures' of one record (made when first asked for)
  OwnedImage fallback_output_;             // the output when it cannot be written directly (then blitted)
  OwnedImage tight_[2];                    // cropped copies of A and B (allocated on first use)
  OwnedBuffer flow_, patch_flow_, middle_, dummy_, clean_, halo_;
  OwnedBuffer hud_runs_;      // RZ+ HUD hold: one run of pairs per picture pixel (product only)
  OwnedBuffer rule_cells_;    // RZ+ HUD rule: per 4 x 4 cell its run and its weight (ZFG_DF_HUD_RULE)
  bool hud_runs_zeroed_ = false;
  bool rule_cells_zeroed_ = false;
  uint32_t rule_pair_ = 0;   // pairs since the cells were zeroed (ZFG_DF_HUD_EVERY)
  std::array<float, 8> hud_params_ = LoadHudParams();   // the rule's weights and gate (kHudRuleWeights; a lab build may override them)
  static std::array<float, 8> LoadHudParams() {
    std::array<float, 8> v;
    for (int k = 0; k < 8; ++k) v[size_t(k)] = kHudRuleWeights[k];
#if defined(ZFG_DF_HUD_LAB) && ZFG_DF_HUD_LAB
    if (const char* e = std::getenv("ZFG_HUD_PARAMS")) {
      char* end = nullptr;
      for (int k = 0; k < 8 && *e; ++k, e = *end == ',' ? end + 1 : end) {
        v[size_t(k)] = std::strtof(e, &end);
        if (end == e) break;
      }
    }
#endif
    return v;
  }   // the HUD rule's cells, zeroed in the flow part
  uint32_t hud_pair_ = 0;     // RZ+ HUD hold: the stamp of the pair being recorded (its runs carry the last pair they were seen in)
  PFN_vkCmdDispatchIndirect cmd_dispatch_indirect_ = nullptr;
  VkSampler sampler_ = VK_NULL_HANDLE;
  uint32_t frame_contexts_ = 1, slot_ = 0;
#ifdef ZFG_DF_PROFILE
  // Diagnosis only (2026-12-08, why one Turnip runs this engine 60 % slower than another): a GPU timestamp after every dispatch; each
  // dispatch is charged the time since the timestamp before it (its barrier and any fill included). Read back when its frame context
  // comes round again; the per-stage means per record are printed to stderr when the context is destroyed.
  static constexpr uint32_t kProfMax = 160, kProfSlots = 8;
  VkQueryPool prof_pool_ = VK_NULL_HANDLE;
  PFN_vkCreateQueryPool prof_create_ = nullptr;
  PFN_vkDestroyQueryPool prof_destroy_ = nullptr;
  PFN_vkCmdResetQueryPool prof_reset_ = nullptr;
  PFN_vkGetQueryPoolResults prof_get_ = nullptr;
  double prof_period_ = 1.0;
  std::array<uint32_t, kProfSlots> prof_n_{};
  std::array<std::array<uint8_t, kProfMax>, kProfSlots> prof_stage_{};
  std::array<double, size_t(Stage::kCount)> prof_sum_{};
  std::array<uint32_t, size_t(Stage::kCount)> prof_cnt_{};
  double prof_total_ = 0.0;
  // ZFG_PROF_COUNT=1 (the device needs pipelineStatisticsQuery): the cleanup's invocations, i.e. how much of the picture it runs over.
  VkQueryPool prof_count_pool_ = VK_NULL_HANDLE;
  PFN_vkCmdBeginQuery prof_begin_query_ = nullptr;
  PFN_vkCmdEndQuery prof_end_query_ = nullptr;
  double prof_cleaned_ = 0.0;
  uint32_t prof_records_ = 0;
  void ProfCollect(uint32_t s) {
    if (prof_n_[s] < 2) return;
    uint64_t ts[kProfMax];
    if (prof_get_(vulkan_.device, prof_pool_, s * kProfMax, prof_n_[s], sizeof(ts), ts, sizeof(uint64_t),
                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return;
    for (uint32_t i = 1; i < prof_n_[s]; ++i) {
      const uint8_t st = prof_stage_[s][i];
      if (st >= uint8_t(Stage::kCount)) continue;
      prof_sum_[st] += double(ts[i] - ts[i - 1]) * prof_period_ * 1e-6;
      ++prof_cnt_[st];
    }
    prof_total_ += double(ts[prof_n_[s] - 1] - ts[0]) * prof_period_ * 1e-6;
    uint64_t cleaned = 0;
    if (prof_begin_query_ && prof_get_(vulkan_.device, prof_count_pool_, s, 1, sizeof(cleaned), &cleaned, sizeof(cleaned),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
      prof_cleaned_ += double(cleaned) / (double(PictureW()) * PictureH());
    ++prof_records_;
    prof_n_[s] = 0;
  }
  void ProfBegin(VkCommandBuffer cmd) {
    if (prof_pool_ == VK_NULL_HANDLE) {
      prof_create_ = reinterpret_cast<PFN_vkCreateQueryPool>(dispatch_.get_device_proc_addr(vulkan_.device, "vkCreateQueryPool"));
      prof_destroy_ = reinterpret_cast<PFN_vkDestroyQueryPool>(dispatch_.get_device_proc_addr(vulkan_.device, "vkDestroyQueryPool"));
      prof_reset_ = reinterpret_cast<PFN_vkCmdResetQueryPool>(dispatch_.get_device_proc_addr(vulkan_.device, "vkCmdResetQueryPool"));
      prof_get_ = reinterpret_cast<PFN_vkGetQueryPoolResults>(dispatch_.get_device_proc_addr(vulkan_.device, "vkGetQueryPoolResults"));
      VkPhysicalDeviceProperties props{};
      dispatch_.get_physical_device_properties(vulkan_.physical_device, &props);
      prof_period_ = props.limits.timestampPeriod;
      VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = kProfMax * kProfSlots;
      if (!prof_create_ || !prof_reset_ || !prof_get_ || prof_create_(vulkan_.device, &qi, vulkan_.allocator, &prof_pool_) != VK_SUCCESS) return;
      if (std::getenv("ZFG_PROF_COUNT")) {
        qi.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        qi.queryCount = kProfSlots;
        qi.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
        if (prof_create_(vulkan_.device, &qi, vulkan_.allocator, &prof_count_pool_) == VK_SUCCESS) {
          prof_begin_query_ = reinterpret_cast<PFN_vkCmdBeginQuery>(dispatch_.get_device_proc_addr(vulkan_.device, "vkCmdBeginQuery"));
          prof_end_query_ = reinterpret_cast<PFN_vkCmdEndQuery>(dispatch_.get_device_proc_addr(vulkan_.device, "vkCmdEndQuery"));
        }
      }
    }
    const uint32_t s = slot_ % kProfSlots;
    ProfCollect(s);
    prof_reset_(cmd, prof_pool_, s * kProfMax, kProfMax);
    if (prof_begin_query_) prof_reset_(cmd, prof_count_pool_, s, 1);
    prof_n_[s] = 0;
    ProfMark(cmd, 255);
  }
  void ProfMark(VkCommandBuffer cmd, uint8_t stage) {
    if (prof_pool_ == VK_NULL_HANDLE) return;
    const uint32_t s = slot_ % kProfSlots;
    if (prof_n_[s] >= kProfMax) return;
    prof_stage_[s][prof_n_[s]] = stage;
    dispatch_.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof_pool_, s * kProfMax + prof_n_[s]++);
  }
  void ProfEnd() {
    if (prof_pool_ == VK_NULL_HANDLE) return;
    static const char* const kNames[] = {"crop", "down", "downB", "up", "patch", "patch1", "dense", "dense1", "final", "clean",
                                         "clist", "cut", "cam", "halo", "alt", "fill", "vote", "fine", "fine1", "ends", "final_all"};
    static_assert(sizeof(kNames) / sizeof(kNames[0]) == size_t(Stage::kCount));
    if (auto props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vulkan_.get_instance_proc_addr(vulkan_.instance, "vkGetPhysicalDeviceProperties2"))) {
      VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
      VkPhysicalDeviceSubgroupSizeControlProperties ssc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, &drv};
      VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &ssc};
      VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
      props2(vulkan_.physical_device, &p2);
      std::fprintf(stderr, "df_profile device %s | %s %s | subgroup %u ops 0x%x | size control min %u max %u stages 0x%x | quad %d sg %d | timestamp period %.4f ns\n",
                   p2.properties.deviceName, drv.driverName, drv.driverInfo, sg.subgroupSize, sg.supportedOperations,
                   ssc.minSubgroupSize, ssc.maxSubgroupSize, ssc.requiredSubgroupSizeStages, int(use_quad_), int(use_subgroup_), prof_period_);
    }
    if (prof_records_ > 0) {
      std::fprintf(stderr, "df_profile records %u total %.3f ms\n", prof_records_, prof_total_ / prof_records_);
      for (size_t k = 0; k < size_t(Stage::kCount); ++k)
        if (prof_cnt_[k] > 0)
          std::fprintf(stderr, "df_profile %-7s %.3f ms per record (%.1f dispatches)\n", kNames[k], prof_sum_[k] / prof_records_,
                       double(prof_cnt_[k]) / prof_records_);
    }
    if (prof_begin_query_ && prof_records_ > 0) std::fprintf(stderr, "df_profile cleaned %.1f %% of the picture\n", 100.0 * prof_cleaned_ / prof_records_);
    if (prof_destroy_) prof_destroy_(vulkan_.device, prof_pool_, vulkan_.allocator);
    if (prof_destroy_ && prof_count_pool_) prof_destroy_(vulkan_.device, prof_count_pool_, vulkan_.allocator);
    prof_begin_query_ = nullptr;
    prof_pool_ = VK_NULL_HANDLE;
  }
#endif
};

}  // namespace

std::unique_ptr<AlgorithmContext> CreateDfContext(const CreateInfo& create_info, Status* status) {
  auto context = std::make_unique<DfContext>(create_info, kFinest, /*starts=*/true, /*product=*/true, /*retain_pyramid=*/true);
  if (!context->Initialize()) {
    if (status) *status = Status::kUnsupported;
    return nullptr;
  }
  if (status) *status = Status::kSuccess;
  return context;
}

std::unique_ptr<DenseFlowSource> CreateDenseFlowSource(const CreateInfo& create_info, uint32_t finest, Status* status, bool starts, bool retain_pyramid) {
  auto context = std::make_unique<DfContext>(create_info, finest, starts, false, retain_pyramid);
  if (!context->Initialize()) {
    if (status) *status = Status::kUnsupported;
    return nullptr;
  }
  if (status) *status = Status::kSuccess;
  return context;
}

}  // namespace zerofg
