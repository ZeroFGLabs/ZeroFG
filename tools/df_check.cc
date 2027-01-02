// Vulkan 1.3 offscreen check for the interpolator. Build and run on Linux with
// c++ -std=c++17 -Iinclude tools/df_check.cc build/libzerofg.a -lvulkan -o check
// export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
// ./check frames.rgba
// ./check grid.rgba --grid && cmp frames.rgba grid.rgba  # force 2D cleanup
// ./check hud.bin --hud && ./check hud2.bin --hud --grid && cmp hud.bin hud2.bin
// ./check direct.bin --direct  # a 10-bit output the engine writes itself, not through the blit
// ./check all.bin --together && cmp direct.bin all.bin  # a pair's three pictures in one pass are those made one by one
// ./check --alloc
// ./check source.bin --source  # exercise the internal DenseFlowSource picture path
// ./check split.bin --split    # compare direct and blitted pictures above the motion resolution
//
// With synchronization validation enabled, look for SYNC-HAZARD on both
// output streams. The source path writes packed A2B10G10R10 instead of RGBA8.
//
// Run both revisions on the same device, driver and build options, saving the
// four frames in separate output files for cmp. The first three phases share a
// pair. Older revisions write the frames and then fail the single-fill check.
// The byte count covers ZeroFG device allocations through Resize, before the
// host allocates any of its own images. It varies with the driver's alignment.
#include "zerofg/zerofg.h"
#include "../src/algorithm.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define REQUIRE(x)                              \
  do {                                          \
    if (!(x)) {                                 \
      std::fprintf(stderr, "failed: %s\n", #x); \
      std::exit(1);                             \
    }                                           \
  } while (0)
namespace {
// Count only engine calls via its Vulkan dispatch resolver.
uint64_t bytes;
uint32_t fills;
bool split = false;
// Simulate a GPU with fewer linear-image features, and a direct 10-bit
// target which supports storage but cannot be a blit destination.
VKAPI_ATTR void VKAPI_CALL Formats(VkPhysicalDevice gpu, VkFormat format, VkFormatProperties* p) {
  vkGetPhysicalDeviceFormatProperties(gpu, format, p);
  p->linearTilingFeatures &= ~(VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                               VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT);
  if (!split && format == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
    p->optimalTilingFeatures &= ~VK_FORMAT_FEATURE_BLIT_DST_BIT;
}
VKAPI_ATTR VkResult VKAPI_CALL Allocate(VkDevice d, const VkMemoryAllocateInfo* m, const VkAllocationCallbacks* a,
                                        VkDeviceMemory* out) {
  bytes += m->allocationSize;
  return vkAllocateMemory(d, m, a, out);
}
VKAPI_ATTR void VKAPI_CALL Fill(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t v) {
  ++fills;
  vkCmdFillBuffer(c, b, o, s, v);
}
bool grid = false;
// Reduce reported limits one at a time. No oversize work is submitted.
enum class Limit { None, Image, Storage, Format } limit = Limit::None;
VKAPI_ATTR VkResult VKAPI_CALL ImageLimits(VkPhysicalDevice gpu, VkFormat format, VkImageType type, VkImageTiling tiling,
                                           VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* p) {
  const auto result = vkGetPhysicalDeviceImageFormatProperties(gpu, format, type, tiling, usage, flags, p);
  if (result == VK_SUCCESS && limit == Limit::Format && format == VK_FORMAT_R16_SFLOAT)
    p->maxExtent.width = 1;  // Stand-in fits, first real pyramid level does not.
  return result;
}
uint32_t indirect = 0;
VKAPI_ATTR void VKAPI_CALL Properties(VkPhysicalDevice gpu, VkPhysicalDeviceProperties* props) {
  vkGetPhysicalDeviceProperties(gpu, props);
  // 641x361 has 943 cleanup tiles and at most 450 quad patch groups.
  if (grid) props->limits.maxComputeWorkGroupCount[0] = 800;
  if (limit == Limit::Image) props->limits.maxImageDimension2D = 640;
  if (limit == Limit::Storage) props->limits.maxStorageBufferRange = 640 * 361 * 4;
}
VKAPI_ATTR void VKAPI_CALL Indirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset) {
  ++indirect;
  vkCmdDispatchIndirect(cmd, buffer, offset);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL DeviceFn(VkDevice d, const char* name) {
  if (!std::strcmp(name, "vkCmdDispatchIndirect")) return PFN_vkVoidFunction(Indirect);
  if (!std::strcmp(name, "vkAllocateMemory")) return PFN_vkVoidFunction(Allocate);
  if (!std::strcmp(name, "vkCmdFillBuffer")) return PFN_vkVoidFunction(Fill);
  return vkGetDeviceProcAddr(d, name);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL InstanceFn(VkInstance i, const char* name) {
  if (!std::strcmp(name, "vkGetPhysicalDeviceProperties")) return PFN_vkVoidFunction(Properties);
  if (!std::strcmp(name, "vkGetPhysicalDeviceImageFormatProperties")) return PFN_vkVoidFunction(ImageLimits);
  if (!std::strcmp(name, "vkGetDeviceProcAddr")) return PFN_vkVoidFunction(DeviceFn);
  if (!std::strcmp(name, "vkGetPhysicalDeviceFormatProperties")) return PFN_vkVoidFunction(Formats);
  return vkGetInstanceProcAddr(i, name);
}
}  // namespace

int main(int argc, char** argv) {
  bool source = false, compat = false, hud = false, direct = false, together = false;
  for (int i = 2; i < argc; ++i) {
    if (!source && !std::strcmp(argv[i], "--source")) source = true;
    else if (!split && !std::strcmp(argv[i], "--split")) split = true;
    else if (!hud && !std::strcmp(argv[i], "--hud")) hud = true;
    else if (!grid && !std::strcmp(argv[i], "--grid")) grid = true;
    else if (!compat && !std::strcmp(argv[i], "--compat")) compat = true;
    else if (!direct && !std::strcmp(argv[i], "--direct")) direct = true;
    else if (!together && !std::strcmp(argv[i], "--together")) together = true;
    else return 2;
  }
  if (argc < 2 || (split && source) || (hud && (source || split)) || ((split || hud) && !std::strcmp(argv[1], "--alloc")) ||
      (direct && (source || split || hud || together)) || (together && (source || split || hud || !std::strcmp(argv[1], "--alloc")))) {
    std::fprintf(stderr, "usage: check output|--alloc [--compat] [--source|--split|--hud] [--direct|--together] [--grid]\n");
    return 2;
  }
  source = source || split;
  // Odd dimensions cover the partial tiles at both edges.
  constexpr uint32_t w = 641, h = 361;
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &app;
  VkInstance instance;
  REQUIRE(vkCreateInstance(&ci, nullptr, &instance) == VK_SUCCESS);
  uint32_t n = 1;
  VkPhysicalDevice gpu;
  REQUIRE(vkEnumeratePhysicalDevices(instance, &n, &gpu) >= 0 && n);
  if (split) {
    VkFormatProperties caps{};
    vkGetPhysicalDeviceFormatProperties(gpu, VK_FORMAT_A2B10G10R10_UNORM_PACK32, &caps);
    if (!(caps.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
      std::fprintf(stderr, "skip --split: A2B10G10R10 cannot receive a blit on this device\n");
      vkDestroyInstance(instance, nullptr);
      return 77;
    }
  }
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
  std::vector<VkQueueFamilyProperties> families(n);
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families.data());
  uint32_t family = 0;
  while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
  REQUIRE(family < n);
  float priority = 1.f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &priority;
  VkPhysicalDeviceFeatures features{};
  features.shaderStorageImageExtendedFormats = VK_TRUE;
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  f13.synchronization2 = f13.maintenance4 = VK_TRUE;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.pEnabledFeatures = &features;
  VkDevice device;
  REQUIRE(vkCreateDevice(gpu, &dci, nullptr, &device) == VK_SUCCESS);
  VkQueue queue;
  vkGetDeviceQueue(device, family, 0, &queue);
  zerofg::CreateInfo info{};
  info.vulkan = {instance, gpu, device, InstanceFn};
  info.capabilities.effective_api_version = app.apiVersion;
  info.capabilities.synchronization2_enabled = info.capabilities.shader_storage_image_extended_formats_enabled = true;
  VkPhysicalDeviceSubgroupProperties group{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &group};
  vkGetPhysicalDeviceProperties2(gpu, &props);
  info.capabilities.subgroup_size = group.subgroupSize;
  info.capabilities.subgroup_supported_operations = group.supportedOperations;
  info.capabilities.subgroup_supported_stages = group.supportedStages;
  info.frame_context_count = 5;
  if (compat) info.backend = zerofg::Backend::kCompat;
  auto fg = source ? nullptr : zerofg::Interpolator::Create(info);
  auto dense = source ? zerofg::CreateDenseFlowSource(info, 1, nullptr, true, true) : nullptr;
  REQUIRE(fg || dense);
  // The pictures of a pair are made together only where the engine writes the output itself.
  const bool ten_bits = hud || direct || together;
  const auto format = ten_bits ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
  if (!dense) {
    // A normalized picture cannot be blitted to integer or depth outputs,
    // even when their format features include BLIT_DST.
    for (VkFormat output : {VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_D32_SFLOAT})
      REQUIRE(fg->Resize(w, h, format, output) == zerofg::Status::kUnsupported);
  }
  auto resize = [&](uint32_t width, uint32_t height) {
    return dense ? dense->Resize(width, height, format) : fg->Resize(width, height, format, format);
  };
  const uint64_t start = bytes;
  for (auto test : {Limit::Image, Limit::Storage}) {
    limit = test;
    REQUIRE(resize(w, h) == zerofg::Status::kUnsupported);
    REQUIRE(bytes == start);
  }
  limit = Limit::None;
  if (dense) {
    for (auto level : {0u, 20u}) {
      auto bad = zerofg::CreateDenseFlowSource(info, level, nullptr);
      REQUIRE(bad && bad->Resize(w, h, format) == zerofg::Status::kInvalidArgument);
      REQUIRE(bytes == start);
    }
  }
  if (!std::strcmp(argv[1], "--alloc")) {
    for (uint32_t height : {720u, 1080u, 2160u}) {
      const uint32_t width = 16 * height / 9;
      bytes = 0;
      REQUIRE(resize(width, height) == zerofg::Status::kSuccess);
      std::printf("%ux%u allocated bytes %llu\n", width, height, (unsigned long long)bytes);
    }
    fg.reset();
    dense.reset();
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
  }
  if (split) {
    // No partial, smaller, nonuniform or oversized picture geometry.
    for (VkExtent2D size : {VkExtent2D{w, 0}, {0, h}, {w / 4, h / 4}, {w, h / 2}, {w + 1, h}, {32768, 32768}}) {
      dense->SetPictureSize(size.width, size.height);
      REQUIRE(resize(w / 2, h / 2) == zerofg::Status::kInvalidArgument);
    }
    dense->SetPictureSize(w, h);
    // The larger picture must fit too, even when the motion image fits.
    for (auto test : {Limit::Image, Limit::Storage}) {
      limit = test;
      REQUIRE(resize(w / 2, h / 2) == zerofg::Status::kUnsupported);
      REQUIRE(bytes == start);
    }
    limit = Limit::None;
  }
  limit = Limit::Format;
  REQUIRE(resize(split ? w / 2 : w, split ? h / 2 : h) == zerofg::Status::kUnsupported);
  limit = Limit::None;
  bytes = start;  // Count only the successful resize below.
  REQUIRE(resize(split ? w / 2 : w, split ? h / 2 : h) == zerofg::Status::kSuccess);
  std::printf("%ux%u allocated bytes %llu\n", w, h, (unsigned long long)bytes);

  VkPhysicalDeviceMemoryProperties memory;
  vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
  auto allocate = [&](VkMemoryRequirements req, VkMemoryPropertyFlags flags) {
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    uint32_t& i = ai.memoryTypeIndex;
    while (i < memory.memoryTypeCount &&
           (!(req.memoryTypeBits & (1u << i)) || (memory.memoryTypes[i].propertyFlags & flags) != flags))
      ++i;
    REQUIRE(i < memory.memoryTypeCount);
    VkDeviceMemory mem;
    REQUIRE(vkAllocateMemory(device, &ai, nullptr, &mem) == VK_SUCCESS);
    return mem;
  };
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = family;
  VkCommandPool pool;
  REQUIRE(vkCreateCommandPool(device, &pci, nullptr, &pool) == VK_SUCCESS);
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  REQUIRE(vkAllocateCommandBuffers(device, &cai, &cmd) == VK_SUCCESS);
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  REQUIRE(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
  // Order host uploads and readbacks only. Do not insert barriers inside Interpolate.
  auto barrier = [&]() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
  };
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = w * h * 4 * 6;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer buffer;
  REQUIRE(vkCreateBuffer(device, &bi, nullptr, &buffer) == VK_SUCCESS);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device, buffer, &req);
  auto host = allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  REQUIRE(vkBindBufferMemory(device, buffer, host, 0) == VK_SUCCESS);
  void* mapped;
  REQUIRE(vkMapMemory(device, host, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
  auto data = static_cast<uint32_t*>(mapped);
  // Images 0..2 are the full pair and output. In split mode add 3..5 for
  // the half-sized pair and output, then 6 for a full-size blit destination.
  // In HUD mode 3 and 4 are the black and white planes; with --together, the second and the third output.
  const int count = split ? 7 : (hud || together ? 5 : 3);
  zerofg::Image images[7]{};
  VkDeviceMemory mem[7];
  VkBufferImageCopy copy{};
  copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  copy.imageExtent = {w, h, 1};
  for (int k = 0; k < count; ++k) {
    auto& im = images[k];
    const bool half = split && k >= 3 && k < 6, output = k == 2 || k >= 5 || (together && k > 2);
    im.format = source && output ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : format;
    im.width = half ? w / 2 : w;
    im.height = half ? h / 2 : h;
    im.layout = VK_IMAGE_LAYOUT_GENERAL;
    im.sequence = k + 1;
    im.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT;
    if (k == 6) im.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
    VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ic.imageType = VK_IMAGE_TYPE_2D;
    ic.format = im.format;
    ic.extent = {im.width, im.height, 1};
    ic.arrayLayers = ic.mipLevels = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT;
    ic.usage = im.usage;
    REQUIRE(vkCreateImage(device, &ic, nullptr, &im.image) == VK_SUCCESS);
    vkGetImageMemoryRequirements(device, im.image, &req);
    mem[k] = allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    REQUIRE(vkBindImageMemory(device, im.image, mem[k], 0) == VK_SUCCESS);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = im.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    REQUIRE(vkCreateImageView(device, &vi, nullptr, &im.view) == VK_SUCCESS);
    VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib.image = im.image;
    ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.newLayout = im.layout;
    ib.subresourceRange = vi.subresourceRange;
    ib.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1,
                         &ib);
    if (output) continue;
    if (hud && k > 2) {
      // A stationary half-transparent HUD covers every tile.
      const float p = k == 3 ? 0.25f : 0.75f;
      VkClearColorValue color{{p, p, p, 1.f}};
      vkCmdClearColorImage(cmd, im.image, im.layout, &color, 1, &vi.subresourceRange);
      continue;
    }
    if (half) {
      VkBufferImageCopy motion = copy;
      motion.bufferOffset = (k - 3) * w * h * 4;
      motion.bufferRowLength = w;
      motion.imageExtent = ic.extent;
      vkCmdCopyBufferToImage(cmd, buffer, im.image, im.layout, 1, &motion);
      continue;
    }
    // Shift a tiled pattern by six pixels between the Reals.
    for (uint32_t y = 0; y < h; y++)
      for (uint32_t x = 0; x < w; x++) {
        const uint32_t a = x - 6 * k;  // wrap the leftmost strip
        const uint32_t q = ((a / 13) ^ (y / 16)) * 1341129;
        data[(k * h + y) * w + x] = ten_bits
            ? 0xc0000000u | (384 + (q & 255)) | ((384 + ((q >> 8) & 255)) << 10) | ((384 + ((q >> 16) & 255)) << 20)
            : 0xff000000u | (q & 0xffffff);
      }
    copy.bufferOffset = k * w * h * 4;
    vkCmdCopyBufferToImage(cmd, buffer, im.image, im.layout, 1, &copy);
  }
  barrier();
  if (split) {
    const auto invalid = zerofg::Status::kInvalidArgument;
    REQUIRE(dense->RecordPicture(cmd, images[3], images[4], images[5]) == invalid);
    REQUIRE(dense->RecordPictureFrom(cmd, images[3], images[4], images[0], images[4], images[2]) == invalid);
    REQUIRE(dense->RecordPictureFrom(cmd, images[3], images[4], images[0], images[1], images[5]) == invalid);
    auto cropped = images[0];
    cropped.active_rect = {1, 0, w - 1, h};
    REQUIRE(dense->RecordPictureFrom(cmd, images[3], images[4], cropped, images[1], images[2]) == invalid);
    REQUIRE(dense->RecordPictureFrom(cmd, images[3], images[4], images[2], images[1], images[2]) == invalid);
  } else {
    // Invalid metadata must be rejected before recording. The original
    // optimal images below must still work on the same context.
    auto rejected = [&](const zerofg::Image& a, const zerofg::Image& out) {
      auto status = dense ? dense->RecordPicture(cmd, a, images[1], out)
                          : fg->Interpolate(cmd, 0, a, images[1], 0.5f, out);
      REQUIRE(status == zerofg::Status::kUnsupported);
    };
    auto a = images[0], target = images[2];
    a.tiling = target.tiling = VK_IMAGE_TILING_LINEAR;
    rejected(a, images[2]);
    rejected(images[0], target);
    if (dense) {
      target = images[2];
      target.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
      rejected(images[0], target);
    }
  }
  zerofg::Interpolator::HudPlanes overlay{images[3], images[4]};
  for (int k = 0; k < 4; ++k) {
    fills = 0;
    if (k == 3 && !split) {
      images[0].sequence = 4;
      images[1].sequence = 5;
    }
    const float phase = k == 3 ? 0.5f : 0.25f * (1 + k);
    const auto& output = images[split && k == 3 ? 6 : (together && k < 3 ? 2 + k : 2)];
    if (split) {
      if (k == 3) {
        // Repeat the direct midpoint via the blit route. Clear the destination
        // so an incomplete blit cannot leave an apparently correct border.
        VkClearColorValue clear{};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, output.image, output.layout, &clear, 1, &range);
        barrier();
      }
      dense->SetPicturePhase(phase, k != 0);
      REQUIRE(dense->RecordPictureFrom(cmd, images[3], images[4], images[0], images[1], output) == zerofg::Status::kSuccess);
    } else if (dense) {
      dense->SetPicturePhase(phase, k == 1 || k == 2);
      REQUIRE(dense->RecordPicture(cmd, images[0], images[1], images[2]) == zerofg::Status::kSuccess);
    } else if (hud) {
      REQUIRE(fg->Interpolate(cmd, k, images[0], images[1], phase, images[2], overlay, overlay) == zerofg::Status::kSuccess);
    } else if (together && k < 3) {
      const float phases[3] = {0.25f, 0.5f, 0.75f};
      if (k == 0) {
        REQUIRE(compat || fg->PicturesTogether() >= 3);  // Compat records them one after the other
        REQUIRE(fg->Interpolate(cmd, 0, images[0], images[1], phases, images + 2, 3) == zerofg::Status::kSuccess);
      }
    } else {
      REQUIRE(fg->Interpolate(cmd, k, images[0], images[1], phase, images[2]) == zerofg::Status::kSuccess);
    }
    barrier();
    copy.bufferOffset = (k + 2) * w * h * 4;
    vkCmdCopyImageToBuffer(cmd, output.image, output.layout, buffer, 1, &copy);
    barrier();
    std::printf("frame %d fills %u\n", k, fills);
  }
  const auto picture_fills = fills;
  if (dense) {
    // A request for flow alone must not clear a picture's tile list.
    if (split) {
      // Changing the request cannot repurpose the live picture resources.
      dense->SetPictureSize(0, 0);
      REQUIRE(dense->RecordPicture(cmd, images[3], images[4], images[5]) == zerofg::Status::kInvalidArgument);
      REQUIRE(dense->RecordPictureFrom(cmd, images[3], images[4], images[0], images[1], images[2]) == zerofg::Status::kInvalidArgument);
    }
    fills = 0;
    const auto* motion = images + (split ? 3 : 0);
    REQUIRE(dense->RecordFlow(cmd, motion[0], motion[1]) == zerofg::Status::kSuccess);
    REQUIRE(fills == 0);
  }
  if (hud) {
    // A nominally full rect on a smaller plane must take the plain path.
    overlay.p.width = w - 1;
    overlay.p.active_rect = {0, 0, w, h};
    fills = 0;
    REQUIRE(fg->Interpolate(cmd, 4, images[0], images[1], 0.5f, images[2], overlay, overlay) == zerofg::Status::kSuccess);
    REQUIRE(fills == 1);
  }
  REQUIRE(indirect == (grid ? 0u : (hud ? 9u : 4u)));
  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  REQUIRE(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(queue) == VK_SUCCESS);
  if (split) {
    // Only a successful Resize makes the smaller picture usable again.
    REQUIRE(vkResetCommandPool(device, pool, 0) == VK_SUCCESS);
    REQUIRE(resize(w / 2, h / 2) == zerofg::Status::kSuccess);
    REQUIRE(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
    REQUIRE(dense->RecordPicture(cmd, images[3], images[4], images[5]) == zerofg::Status::kSuccess);
    REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);
    REQUIRE(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    REQUIRE(vkQueueWaitIdle(queue) == VK_SUCCESS);
  }
  const auto* frames = data + w * h * 2;
  REQUIRE(std::memcmp(frames, frames + 2 * w * h, w * h * 4) != 0);
  auto* out = std::fopen(argv[1], "wb");
  REQUIRE(out && std::fwrite(frames, w * h * 4, 4, out) == 4);
  REQUIRE(std::fclose(out) == 0);
  const bool midpoint_matches = !split || std::memcmp(frames + w * h, frames + 3 * w * h, w * h * 4) == 0;
  vkUnmapMemory(device, host);
  fg.reset();
  dense.reset();
  vkDestroyCommandPool(device, pool, nullptr);
  for (int i = 0; i < count; ++i) {
    vkDestroyImageView(device, images[i].view, nullptr);
    vkDestroyImage(device, images[i].image, nullptr);
    vkFreeMemory(device, mem[i], nullptr);
  }
  vkDestroyBuffer(device, buffer, nullptr);
  vkFreeMemory(device, host, nullptr);
  vkDestroyDevice(device, nullptr);
  vkDestroyInstance(instance, nullptr);
  REQUIRE(picture_fills == (hud ? 3u : 1u));
  REQUIRE(midpoint_matches);
}
