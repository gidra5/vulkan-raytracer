#version 460
#extension GL_EXT_ray_tracing : require
#include "common.glsl"
layout(location=0) rayPayloadInEXT Payload hit;

void main() {
    // Instance 0 contains two hardware triangles per rectangle.
    // Instance 1 contains one procedural primitive per analytic sphere.
    uint index = uint(gl_PrimitiveID);
    if (gl_InstanceCustomIndexEXT == 0) index /= 2;
    hit.objectID = gl_InstanceCustomIndexEXT + index;
    vec4 geometry = objects[hit.objectID].geometry;
    hit.dist = gl_HitTEXT;
    hit.normal = geometry.w == 0. ? geometry.xyz :
        normalize((gl_ObjectRayOriginEXT - geometry.xyz) + hit.dist * gl_ObjectRayDirectionEXT);
}
