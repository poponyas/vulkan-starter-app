#version 450 core

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 world_normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec4 shadow_position;
layout(location = 0) out vec4 out_color;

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

layout(set = 0, binding = 1) uniform sampler2D albedo_texture;
layout(set = 0, binding = 2) uniform sampler2DShadow shadow_texture;

void main() {
    vec3 albedo = texture(albedo_texture, uv).rgb;
    vec3 N = normalize(world_normal);
    vec3 L = -globals.light_direction.xyz;
    vec3 view_direction = globals.camera_position.xyz - world_position;
    vec3 V = view_direction / max(length(view_direction), 0.0001);
    vec3 halfway = L + V;
    vec3 H = halfway / max(length(halfway), 0.0001);
    float diffuse = max(dot(N, L), 0.0);
    float specular = diffuse > 0.0
        ? pow(max(dot(N, H), 0.0), globals.specular.w) : 0.0;
    vec3 ambient = globals.ambient_color.rgb * globals.ambient_color.w * albedo;
    vec3 light = globals.light_color.rgb * globals.light_color.w;
    vec3 shadow_uv = shadow_position.xyz / shadow_position.w;
    shadow_uv.xy = shadow_uv.xy * 0.5 + 0.5;
    float visibility = 1.0;
    if (all(greaterThanEqual(shadow_uv, vec3(0.0))) && all(lessThanEqual(shadow_uv, vec3(1.0))))
        visibility = texture(shadow_texture, shadow_uv);
    vec3 color = ambient + visibility * light * (albedo * diffuse + globals.specular.rgb * specular);
    out_color = vec4(color, 1.0);
}
