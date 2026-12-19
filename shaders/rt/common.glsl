// Identical std430 layout to scene::Primitive. Sphere radius is positive,
// triangle records carry a flat face normal with w == 0.
struct Primitive {
    vec4 geometry;
    vec4 albedoChance;
    vec4 specularRoughness;
    vec4 glassEmission;
};
layout(set=0, binding=1, std430) readonly buffer Scene { Primitive objects[]; };
struct Payload { vec3 normal; float dist; uint objectID; };
