#version 460
#extension GL_EXT_ray_tracing : require
#include "common.glsl"
layout(location=0) rayPayloadInEXT Payload hit;
void main() { hit.dist = -1.; }
