#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 world_normal;
layout(location = 2) out vec2 uv;
layout(location = 3) out vec4 shadow_position;

layout(set = 0, binding = 0, std140) uniform ModelUniforms {
    mat4 model;
    mat4 view_projection;
    mat4 shadow_view_projection;
    mat4 normal_matrix;
    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color;
    vec4 ambient_color;
    vec4 specular;
} globals;

void main() {
    vec4 position = globals.model * vec4(in_position, 1.0);
    world_position = position.xyz;
    world_normal = mat3(globals.normal_matrix) * in_normal;
    uv = in_uv;
    shadow_position = globals.shadow_view_projection * position;
    gl_Position = globals.view_projection * position;
}
