#pragma once

#include "graphics_internal.hpp"

namespace graphics {

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
};

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
};

void check(VkResult result, const char* operation);
Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool device_local = false);
void writeBuffer(const Buffer& buffer, const void* data, VkDeviceSize size, VkDeviceSize offset = 0);
Buffer uploadBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage);
void destroyBuffer(Buffer& buffer);
Texture loadTexture(const char* path);
Texture createShadowMap(uint32_t size);
void destroyTexture(Texture& texture);
VkShaderModule loadShader(const char* path);

}
