#version 450 core

layout(location = 0) in vec3 in_position;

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
    gl_Position = globals.shadow_view_projection * globals.model * vec4(in_position, 1.0);
}
