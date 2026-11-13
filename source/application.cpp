#include "application.hpp"
#include "graphics.hpp"

#include <imgui.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <exception>
#include <array>
#include <cstddef>
#include <iostream>
#include <iterator>

namespace application {
namespace {

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
};

struct alignas(16) ModelUniforms {
    glm::mat4 model;
    glm::mat4 view_projection;
    glm::mat4 normal_matrix;
    glm::vec4 camera_position;
    glm::vec4 light_direction;
    glm::vec4 light_color;
    glm::vec4 ambient_color;
    glm::vec4 specular;
};
static_assert(sizeof(Vertex) == 8 * sizeof(float));
static_assert(sizeof(ModelUniforms) == 272);
static_assert(offsetof(ModelUniforms, camera_position) == 192);

constexpr uint32_t model_count = 1;
VkDeviceSize uniform_stride = 0;

graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;
graphics::Buffer uniform_buffer;
graphics::Texture texture;
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
VkShaderModule vertex_shader = VK_NULL_HANDLE;
VkShaderModule fragment_shader = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

struct ModelControls {
    float position[3] = {0.0f, 0.0f, 0.0f};
    float rotation[3] = {25.0f, -35.0f, 0.0f};
    float scale[3] = {1.0f, 1.0f, 1.0f};
};

struct Controls {
    ModelControls models[model_count] = {};
    float camera_position[3] = {0.0f, 0.0f, 3.5f};
    float camera_rotation[3] = {0.0f, 0.0f, 0.0f};
    float light_direction[3] = {-0.6f, -1.0f, -0.8f};
    float light_color[3] = {1.0f, 1.0f, 1.0f};
    float light_intensity = 1.0f;
    float ambient_color[3] = {1.0f, 1.0f, 1.0f};
    float ambient_intensity = 0.12f;
    float specular_color[3] = {1.0f, 1.0f, 1.0f};
    float shininess = 32.0f;
    float fov = 60.0f;
    float ortho_size = 1.5f;
    float near_plane = 0.1f;
    float far_plane = 100.0f;
    bool perspective = true;
};
Controls controls;

std::array<Vertex, 24> vertices;
std::array<uint16_t, 36> indices;

void createCube() {
    const glm::vec3 positions[] = {
        {-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f},
        {0.5f, 0.5f, -0.5f}, {-0.5f, 0.5f, -0.5f},
        {-0.5f, -0.5f, 0.5f}, {0.5f, -0.5f, 0.5f},
        {0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f},
    };
    const uint16_t faces[][4] = {
        {4, 5, 6, 7}, {0, 3, 2, 1}, {0, 4, 7, 3},
        {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 7, 6, 2},
    };
    const uint16_t triangles[] = {0, 1, 2, 0, 2, 3};
    const glm::vec2 uv[][4] = {
        {{0, 1}, {1, 1}, {1, 0}, {0, 0}},
        {{1, 1}, {1, 0}, {0, 0}, {0, 1}},
        {{0, 1}, {1, 1}, {1, 0}, {0, 0}},
        {{1, 1}, {1, 0}, {0, 0}, {0, 1}},
        {{0, 1}, {1, 1}, {1, 0}, {0, 0}},
        {{0, 0}, {0, 1}, {1, 1}, {1, 0}},
    };
    const glm::vec2 atlas_offsets[] = {
        {0.5f, 0.0f}, {0.5f, 0.0f}, {0.5f, 0.0f},
        {0.5f, 0.0f}, {0.0f, 0.5f}, {0.0f, 0.0f},
    };
    for (size_t face = 0; face < std::size(faces); ++face) {
        const glm::vec3 a = positions[faces[face][0]];
        const glm::vec3 b = positions[faces[face][1]];
        const glm::vec3 c = positions[faces[face][2]];
        const glm::vec3 normal = glm::normalize(glm::cross(b - a, c - a));
        for (size_t v = 0; v < 4; ++v)
            vertices[face * 4 + v] = {
                positions[faces[face][v]], normal, uv[face][v] * 0.5f + atlas_offsets[face]
            };
        for (size_t i = 0; i < 6; ++i)
            indices[face * 6 + i] = static_cast<uint16_t>(face * 4 + triangles[i]);
    }
}

glm::mat4 makeTransform(const float* position, const float* rotation) {
    glm::mat4 transform = glm::translate(glm::mat4(1.0f), glm::make_vec3(position));
    transform = glm::rotate(transform, glm::radians(rotation[2]), glm::vec3(0, 0, 1));
    transform = glm::rotate(transform, glm::radians(rotation[1]), glm::vec3(0, 1, 0));
    return glm::rotate(transform, glm::radians(rotation[0]), glm::vec3(1, 0, 0));
}

void createDescriptors() {
    const auto device = graphics::internal::context.device;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {.binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT},
        {.binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
    };
    const VkDescriptorSetLayoutCreateInfo layout = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = bindings,
    };
    graphics::check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &descriptor_set_layout),
          "Create descriptor set layout");
    const VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
    };
    const VkDescriptorPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 2,
        .pPoolSizes = pool_sizes,
    };
    graphics::check(vkCreateDescriptorPool(device, &pool, nullptr, &descriptor_pool),
          "Create descriptor pool");
    const VkDescriptorSetAllocateInfo allocation = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };
    graphics::check(vkAllocateDescriptorSets(device, &allocation, &descriptor_set),
          "Allocate descriptor set");
    const VkDescriptorBufferInfo buffer = {
        .buffer = uniform_buffer.handle,
        .offset = 0,
        .range = sizeof(ModelUniforms),
    };
    const VkDescriptorImageInfo image = {
        .sampler = texture.sampler,
        .imageView = texture.view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet writes[] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = descriptor_set,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .pBufferInfo = &buffer},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = descriptor_set,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &image},
    };
    vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
}

void createPipeline() {
    auto& context = graphics::internal::context;
    const VkPipelineLayoutCreateInfo layout = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &descriptor_set_layout,
    };
    graphics::check(vkCreatePipelineLayout(context.device, &layout, nullptr, &pipeline_layout),
          "Create pipeline layout");
    const VkPipelineShaderStageCreateInfo stages[] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertex_shader, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragment_shader, .pName = "main"},
    };
    const VkVertexInputBindingDescription binding = {
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    const VkVertexInputAttributeDescription attributes[] = {
        {.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .offset = offsetof(Vertex, position)},
        {.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .offset = offsetof(Vertex, normal)},
        {.location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
         .offset = offsetof(Vertex, uv)},
    };
    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = attributes,
    };
    const VkPipelineInputAssemblyStateCreateInfo assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkPipelineViewportStateCreateInfo viewport = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisampling = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo depth = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendAttachmentState attachment = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo blending = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &attachment,
    };
    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = states,
    };
    const VkGraphicsPipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &assembly,
        .pViewportState = &viewport,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = &depth,
        .pColorBlendState = &blending,
        .pDynamicState = &dynamic,
        .layout = pipeline_layout,
        .renderPass = context.render_pass,
        .subpass = 0,
    };
    graphics::check(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
          "Create graphics pipeline");
}

}

bool initialize() {
    try {
        createCube();
        vertex_buffer = graphics::uploadBuffer(vertices.data(), sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        index_buffer = graphics::uploadBuffer(indices.data(), sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        texture = graphics::loadTexture("textures/albedo.png");
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
        const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
        uniform_stride = (sizeof(ModelUniforms) + alignment - 1) & ~(alignment - 1);
        uniform_buffer = graphics::createBuffer(uniform_stride * model_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        createDescriptors();
        vertex_shader = graphics::loadShader("shaders/cube.vert.spv");
        fragment_shader = graphics::loadShader("shaders/cube.frag.spv");
        createPipeline();
        return true;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        shutdown();
        return false;
    }
}

void shutdown() {
    auto& context = graphics::internal::context;

    vkQueueWaitIdle(context.graphics_queue);
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    vkDestroyShaderModule(context.device, vertex_shader, nullptr);
    vkDestroyShaderModule(context.device, fragment_shader, nullptr);
    vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
    pipeline = VK_NULL_HANDLE;
    pipeline_layout = VK_NULL_HANDLE;
    vertex_shader = fragment_shader = VK_NULL_HANDLE;
    descriptor_pool = VK_NULL_HANDLE;
    descriptor_set_layout = VK_NULL_HANDLE;
    descriptor_set = VK_NULL_HANDLE;
    graphics::destroyBuffer(uniform_buffer);
    graphics::destroyTexture(texture);
    graphics::destroyBuffer(index_buffer);
    graphics::destroyBuffer(vertex_buffer);
}

void update([[maybe_unused]] double time) {
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(350, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 3 - Texture mapping");
    ImGui::TextUnformatted("Variant 12: regular hexahedron");
    ImGui::TextUnformatted("Albedo: textures/albedo.png");
    ImGui::PushItemWidth(175.0f);
    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Camera position", controls.camera_position, -10.0f, 10.0f);
        ImGui::SliderFloat3("Camera rotation", controls.camera_rotation, -180.0f, 180.0f, "%.0f deg");
        ImGui::Checkbox("Perspective", &controls.perspective);
        if (controls.perspective)
            ImGui::SliderFloat("FOV", &controls.fov, 25.0f, 90.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
        else
            ImGui::SliderFloat("Half-height", &controls.ortho_size, 0.6f, 4.0f);
        ImGui::SliderFloat("Near plane", &controls.near_plane, 0.01f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Far plane", &controls.far_plane, 5.0f, 100.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Ray direction", controls.light_direction, -1.0f, 1.0f);
        ImGui::ColorEdit3("Light color", controls.light_color);
        ImGui::SliderFloat("Light intensity", &controls.light_intensity, 0.0f, 3.0f);
    }
    if (ImGui::CollapsingHeader("Ambient", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Ambient color", controls.ambient_color);
        ImGui::SliderFloat("Ambient intensity", &controls.ambient_intensity, 0.0f, 1.0f);
    }
    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Specular color", controls.specular_color);
        ImGui::SliderFloat("Shininess", &controls.shininess, 1.0f, 256.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::CollapsingHeader("Model")) {
        auto& model = controls.models[0];
        ImGui::SliderFloat3("Position", model.position, -1.5f, 1.5f);
        ImGui::SliderFloat3("Rotation", model.rotation, -180.0f, 180.0f, "%.0f deg");
        ImGui::SliderFloat3("Scale", model.scale, 0.1f, 2.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::Button("Reset")) controls = Controls{};
    ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);
    ImGui::PopItemWidth();
    ImGui::End();

    const auto extent = graphics::internal::context.swapchain_extent;
    if (extent.width == 0 || extent.height == 0) return;
    const float aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
    const glm::mat4 view = glm::inverse(makeTransform(controls.camera_position, controls.camera_rotation));
    const float half_height = controls.ortho_size;
    glm::mat4 projection = controls.perspective
        ? glm::perspectiveRH_ZO(glm::radians(controls.fov), aspect, controls.near_plane, controls.far_plane)
        : glm::orthoRH_ZO(-half_height * aspect, half_height * aspect,
                         -half_height, half_height, controls.near_plane, controls.far_plane);
    projection[1][1] *= -1.0f;
    glm::vec3 direction = glm::make_vec3(controls.light_direction);
    if (glm::dot(direction, direction) < 0.000001f) direction = glm::vec3(0, -1, 0);
    for (uint32_t i = 0; i < model_count; ++i) {
        const auto& object = controls.models[i];
        const glm::mat4 model = glm::scale(makeTransform(object.position, object.rotation),
                                          glm::make_vec3(object.scale));
        const ModelUniforms uniforms = {
            .model = model,
            .view_projection = projection * view,
            .normal_matrix = glm::transpose(glm::inverse(model)),
            .camera_position = glm::vec4(glm::make_vec3(controls.camera_position), 1.0f),
            .light_direction = glm::vec4(glm::normalize(direction), 0.0f),
            .light_color = glm::vec4(glm::make_vec3(controls.light_color), controls.light_intensity),
            .ambient_color = glm::vec4(glm::make_vec3(controls.ambient_color), controls.ambient_intensity),
            .specular = glm::vec4(glm::make_vec3(controls.specular_color), controls.shininess),
        };
        graphics::writeBuffer(uniform_buffer, &uniforms, sizeof(uniforms), i * uniform_stride);
    }
}

void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;
    graphics::check(vkResetCommandBuffer(fd.command_buffer, 0), "Reset application command buffer");
    const VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    graphics::check(vkBeginCommandBuffer(fd.command_buffer, &begin), "Begin application command buffer");
    const VkClearValue clear[] = {
        {.color = {{0.08f, 0.08f, 0.10f, 1.0f}}},
        {.depthStencil = {1.0f, 0}},
    };
    const VkRenderPassBeginInfo pass = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = {.extent = context.swapchain_extent},
        .clearValueCount = 2,
        .pClearValues = clear,
    };
    vkCmdBeginRenderPass(fd.command_buffer, &pass, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport = {
        .width = static_cast<float>(context.swapchain_extent.width),
        .height = static_cast<float>(context.swapchain_extent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    const VkRect2D scissor = {.extent = context.swapchain_extent};
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.handle, &offset);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.handle, 0, VK_INDEX_TYPE_UINT16);
    for (uint32_t i = 0; i < model_count; ++i) {
        const uint32_t dynamic_offset = static_cast<uint32_t>(i * uniform_stride);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipeline_layout, 0, 1, &descriptor_set, 1, &dynamic_offset);
        vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(std::size(indices)), 1, 0, 0, 0);
    }
    vkCmdEndRenderPass(fd.command_buffer);
    graphics::check(vkEndCommandBuffer(fd.command_buffer), "End application command buffer");
}

}
