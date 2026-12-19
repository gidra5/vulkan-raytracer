use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Primitive {
    geometry: [f32; 4],
    albedo_chance: [f32; 4],
    specular_roughness: [f32; 4],
    glass_emission: [f32; 4],
}
pub(super) struct Scene {
    pub vertices: Vec<[f32; 3]>,
    pub bounds: Vec<[f32; 6]>,
    pub objects: Vec<Primitive>,
}
impl Scene {
    fn quad(
        &mut self,
        center: [f32; 3],
        axis: usize,
        sign: f32,
        extent: [f32; 2],
        color: [f32; 3],
        emission: f32,
    ) {
        let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
        for (x, y) in [
            (-1., -1.),
            (1., -1.),
            (1., 1.),
            (-1., -1.),
            (1., 1.),
            (-1., 1.),
        ] {
            let mut p = center;
            p[u] += x * extent[0];
            p[v] += y * extent[1];
            self.vertices.push(p);
        }
        let mut geometry = [0.; 4];
        geometry[axis] = sign;
        self.objects.push(Primitive {
            geometry,
            albedo_chance: [color[0], color[1], color[2], 0.],
            specular_roughness: [0.; 4],
            glass_emission: [0., emission, 0., 0.],
        });
    }

    fn sphere(
        &mut self,
        geometry: [f32; 4],
        albedo_chance: [f32; 4],
        specular_roughness: [f32; 4],
        index: f32,
    ) {
        let [x, y, z, r] = geometry;
        self.bounds.push([x - r, y - r, z - r, x + r, y + r, z + r]);
        self.objects.push(Primitive {
            geometry,
            albedo_chance,
            specular_roughness,
            glass_emission: [index, 0., 0., 0.],
        });
    }

    pub fn new() -> Self {
        let mut s = Self {
            vertices: vec![],
            bounds: vec![],
            objects: vec![],
        };
        // Interior faces of the compute scene. The emitter sits just below the ceiling.
        let white = [1.; 3];
        s.quad([0., -1., 0.], 1, 1., [20., 20.], white, 0.);
        s.quad([-3., 0., 0.], 0, 1., [20., 20.], white, 0.);
        s.quad([0., 0., 4.9], 2, -1., [20., 9.], [1., 1., 0.], 0.);
        s.quad([0., 0., -6.9], 2, 1., [20., 9.], [0., 1., 1.], 0.);
        s.quad([0., 6.9, 0.], 1, -1., [20., 20.], white, 0.);
        s.quad([2., 6.89 - 0.001, 1.], 1, -1., [1., 1.], white, 16.);
        s.quad([18.9, 0., 0.], 0, -1., [20., 20.], white, 0.);
        let clear = [1., 1., 1., 0.];
        s.sphere([-1., 0., 0., 1.], [0., 1., 0., 1.], [0., 1., 0., 0.05], 0.);
        s.sphere([-1., 0., -2., 1.], [0., 0.5, 0.5, 0.], [0.; 4], 0.);
        s.sphere([0., 2., 0., 0.5], clear, [0.; 4], 1.5);
        for i in 0..10 {
            let x = i as f32;
            let a = (1. + (2. * (x - 3.)).exp()).ln() * 0.5;
            let b = (-0.6 * x).exp();
            for (j, ior) in [1. + a, b / (1. + b), -a].into_iter().enumerate() {
                s.sphere([0.5 + x, -0.5, 1.5 + j as f32, 0.5], clear, [0.; 4], ior);
            }
        }
        for i in 0..7 {
            for j in 0..7 {
                s.sphere(
                    [1.5 + j as f32, -0.5, -1.5 - i as f32, 0.5],
                    [1., 1., 1., j as f32 / 6.],
                    [0.8, 0.2, 0.8, i as f32 / 6.],
                    0.,
                );
            }
        }
        s.sphere([-1., 0., 2., 1.], [1.; 4], [1.; 4], 0.);
        s
    }
}
#[test]
fn geometry_matches_shader_indices() {
    let s = Scene::new();
    assert_eq!(s.vertices.len(), 7 * 6);
    assert_eq!(s.bounds.len(), 83);
    assert_eq!(s.objects.len(), 90);
    assert_eq!(std::mem::size_of::<Primitive>(), 64);
    for (b, p) in s.bounds.iter().zip(&s.objects[7..]) {
        for axis in 0..3 {
            assert_eq!(b[axis], p.geometry[axis] - p.geometry[3]);
            assert_eq!(b[axis + 3], p.geometry[axis] + p.geometry[3]);
        }
    }
}
