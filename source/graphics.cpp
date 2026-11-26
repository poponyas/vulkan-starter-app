#include "graphics.hpp"

#include <lodepng.h>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace graphics {

namespace {

void submitUpload(const std::function<void(VkCommandBuffer)>& record) {
    auto& context = internal::context;
    VkCommandPool pool = VK_NULL_HANDLE;
    const VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = context.graphics_queue_index,
    };
    check(vkCreateCommandPool(context.device, &pool_info, nullptr, &pool), "Create upload pool");
    try {
        const VkCommandBufferAllocateInfo allocation = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VkCommandBuffer command_buffer;
        check(vkAllocateCommandBuffers(context.device, &allocation, &command_buffer), "Allocate upload commands");
        const VkCommandBufferBeginInfo begin = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        check(vkBeginCommandBuffer(command_buffer, &begin), "Begin upload commands");
        record(command_buffer);
        check(vkEndCommandBuffer(command_buffer), "End upload commands");
        const VkSubmitInfo submit = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &command_buffer,
        };
        check(vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE), "Submit upload");
        check(vkQueueWaitIdle(context.graphics_queue), "Wait for upload");
    } catch (...) {
        vkDestroyCommandPool(context.device, pool, nullptr);
        throw;
    }
    vkDestroyCommandPool(context.device, pool, nullptr);
}

}

void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + " (VkResult " +
                                 std::to_string(result) + ")");
}

Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool device_local) {
    const VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VmaAllocationCreateInfo memory = {
        .usage = device_local ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE : VMA_MEMORY_USAGE_AUTO,
    };
    if (device_local)
        memory.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    else
        memory.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    Buffer buffer;
    check(vmaCreateBuffer(internal::context.allocator, &info, &memory,
                          &buffer.handle, &buffer.allocation, nullptr), "Create application buffer");
    return buffer;
}

void writeBuffer(const Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset) {
    auto allocator = internal::context.allocator;
    void* mapped = nullptr;
    check(vmaMapMemory(allocator, buffer.allocation, &mapped), "Map application buffer");
    std::memcpy(static_cast<unsigned char*>(mapped) + offset, data, static_cast<size_t>(size));
    const VkResult result = vmaFlushAllocation(allocator, buffer.allocation, offset, size);
    vmaUnmapMemory(allocator, buffer.allocation);
    check(result, "Flush application buffer");
}

Buffer uploadBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buffer buffer;
    try {
        writeBuffer(staging, data, size);
        buffer = createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        submitUpload([&](VkCommandBuffer commands) {
            const VkBufferCopy copy = {.size = size};
            vkCmdCopyBuffer(commands, staging.handle, buffer.handle, 1, &copy);
            const VkMemoryBarrier barrier = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
            };
            vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1, &barrier,
                                 0, nullptr, 0, nullptr);
        });
    } catch (...) {
        destroyBuffer(buffer);
        destroyBuffer(staging);
        throw;
    }
    destroyBuffer(staging);
    return buffer;
}

void destroyBuffer(Buffer& buffer) {
    if (buffer.handle != VK_NULL_HANDLE)
        vmaDestroyBuffer(internal::context.allocator, buffer.handle, buffer.allocation);
    buffer = {};
}

Texture loadTexture(const char* path) {
    std::vector<unsigned char> pixels;
    unsigned width = 0, height = 0;
    const unsigned error = lodepng::decode(pixels, width, height, path);
    if (error != 0)
        throw std::runtime_error(std::string("Cannot load texture: ") + path + ": " + lodepng_error_text(error));

    auto& context = internal::context;
    Texture texture;
    texture.format = VK_FORMAT_R8G8B8A8_SRGB;
    Buffer staging;
    try {
        const VkImageCreateInfo image = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = texture.format,
            .extent = {width, height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        const VmaAllocationCreateInfo memory = {
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        };
        check(vmaCreateImage(context.allocator, &image, &memory, &texture.image,
                             &texture.allocation, nullptr), "Create texture image");
        staging = createBuffer(pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        writeBuffer(staging, pixels.data(), pixels.size());
        submitUpload([&](VkCommandBuffer commands) {
            VkImageMemoryBarrier barrier = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = texture.image,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                                 0, nullptr, 1, &barrier);
            const VkBufferImageCopy copy = {
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {width, height, 1},
            };
            vkCmdCopyBufferToImage(commands, staging.handle, texture.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
                                 0, nullptr, 1, &barrier);
        });
        const VkImageViewCreateInfo view = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = texture.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = texture.format,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        check(vkCreateImageView(context.device, &view, nullptr, &texture.view), "Create texture view");
        const VkSamplerCreateInfo sampler = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_NEAREST,
            .minFilter = VK_FILTER_NEAREST,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        };
        check(vkCreateSampler(context.device, &sampler, nullptr, &texture.sampler), "Create texture sampler");
    } catch (...) {
        destroyBuffer(staging);
        destroyTexture(texture);
        throw;
    }
    destroyBuffer(staging);
    return texture;
}

Texture createShadowMap(uint32_t size) {
    auto& context = internal::context;
    Texture texture;
    const VkFormat candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (VkFormat format : candidates) {
        VkFormatProperties properties;
        vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &properties);
        if ((properties.optimalTilingFeatures & required) == required) {
            texture.format = format;
            break;
        }
    }
    if (texture.format == VK_FORMAT_UNDEFINED)
        throw std::runtime_error("No supported shadow map depth format");
    try {
        const VkImageCreateInfo image = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = texture.format,
            .extent = {size, size, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        const VmaAllocationCreateInfo memory = {
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        };
        check(vmaCreateImage(context.allocator, &image, &memory, &texture.image,
                             &texture.allocation, nullptr), "Create shadow map");
        const VkImageViewCreateInfo view = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = texture.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = texture.format,
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
        };
        check(vkCreateImageView(context.device, &view, nullptr, &texture.view), "Create shadow map view");
        const VkSamplerCreateInfo sampler = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_NEAREST,
            .minFilter = VK_FILTER_NEAREST,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .compareEnable = VK_TRUE,
            .compareOp = VK_COMPARE_OP_LESS,
            .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
        };
        check(vkCreateSampler(context.device, &sampler, nullptr, &texture.sampler), "Create shadow sampler");
    } catch (...) {
        destroyTexture(texture);
        throw;
    }
    return texture;
}

void destroyTexture(Texture& texture) {
    auto& context = internal::context;
    vkDestroySampler(context.device, texture.sampler, nullptr);
    vkDestroyImageView(context.device, texture.view, nullptr);
    if (texture.image != VK_NULL_HANDLE)
        vmaDestroyImage(context.allocator, texture.image, texture.allocation);
    texture = {};
}

VkShaderModule loadShader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error(std::string("Cannot open shader: ") + path +
                                 "; launch from the project directory using ./run.sh");
    const auto size = file.tellg();
    if (size < 20 || size % 4 != 0)
        throw std::runtime_error(std::string("Invalid SPIR-V size: ") + path);
    std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), size) || code[0] != 0x07230203)
        throw std::runtime_error(std::string("Invalid SPIR-V file: ") + path);
    const VkShaderModuleCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = static_cast<size_t>(size),
        .pCode = code.data(),
    };
    VkShaderModule shader = VK_NULL_HANDLE;
    check(vkCreateShaderModule(internal::context.device, &info, nullptr, &shader),
          "Create shader module");
    return shader;
}

}
