# Exterior scattering from rigid and porous patches

## Infinite rigid wall

Set `solver_options.symmetry` to `ground` on a CPU or CUDA worker advertising
`ground_scattering_v1`. The rigid plane is Y=0, with mesh and receivers in
Y >= 0. Open perimeter edges must lie exactly on Y=0. Omit any rear cap on
the wall. The physical surface normals point into the air.

Each incident port drives a plane wave and its coherent rigid-wall reflection.
Scattered pressure is the change relative to that bare-wall background. Total
pressure restores both waves, including their phase relative to the requested
origin. Absorbed power integrates the physical Miki surfaces once. To reproduce
the full-space mirror comparison, run `python scripts/qualify_wall_scattering.py
--backend cpu` or use `--backend cuda`.

## Scope and evidence

A stationary, closed, outward-oriented surface in one unbounded air region is sufficient for the first diffuser. Give independent incident plane waves their own excitation columns and return complex scattered pressure at specified receiver coordinates. CPU and CUDA already provide the required Helmholtz operators and receiver kernels. The standalone study exercises them without changing the released worker.

The existing `continuous_incident_fields` audit provides a precedent for incident Cauchy data. Its two fixed monopoles, positive-time convention and coupled-speaker termination belong to that audit. In the exterior request path, `exterior_excitations` expects moving-source ports or the separate transducer route. The Miki boundary parser currently builds a **bounded-domain FEM** wall contribution.

## Boundary condition and field convention

Reuse `BeatEngineCoupled.miki_rigid_backed_surface_admittance` directly. It returns dimensional admittance Y in m/(Pa s), handles both engine phasors and checks passivity. Supply the exterior region's sound speed and density, frequency, absorber depth and flow resistivity. Apply Y locally to total pressure. Local incidence follows from solving the wave equation on the curved surface. Applying the aperture model's extra angle-dependent reflection factor here would count incidence twice.

For BEAT's nodal pressure (P1) and one normal derivative per triangular face (DP0), let C map nodal **total** pressure to total normal derivative. Each porous row has three entries equal to `-neumann_scale(rho, omega) * Y / 3`; rigid rows are zero. The minus sign converts inward material velocity to the mesh normal pointing into the fluid. For a unit-amplitude plane wave with propagation direction d, sample incident pressure at nodes and integrate its directional normal derivative over each face.

With outgoing operators satisfying A p = B q, the scattered-field formulation is

    g = C p_inc - q_inc
    (A - B C) p_scat = B g
    q_scat = C p_scat + g

Run the existing exterior receiver evaluator on the **scattered** traces. For a total-field request add incident pressure analytically at the receiver. Returning total pressure to FORMA's diffusion metric would introduce the direct incident wave into the directional distribution.

## Reference checks

Run from the repository root with the matching instantiated Julia environment:

    julia --threads=4 --project=src/beat_engine/julia_local src/beat_engine/julia_local/scripts/qualify_exterior_scattering.jl
    julia --threads=4 --project=src/beat_engine/julia_cuda src/beat_engine/julia_local/scripts/qualify_exterior_scattering.jl --cuda

An optional final argument selects a small Gmsh 2.2 surface **in metres** with physical tags 1 (rigid) and 2 (test patch). The gate compares an all-rigid control with the same mesh carrying a 0.1 m Miki treatment at 19,000 Pa s/m². It runs two incident directions and three receivers at 350, 1000 and 2500 Hz. Its CUDA route assembles the operators, solves the modified system and evaluates receivers on the device. Incident samples and the face map are prepared on the host. The dense face map is for small fixtures.

On a GeForce RTX 2080 Ti, the repository's closed exterior fixture produced relative CPU/CUDA differences below 4e-15 in Float64 (norm over complex receiver fields). The two CPU phasors agreed under conjugation. These checks establish backend consistency. A separate 0.1 m sphere tests the underlying physics against an analytical solution for uniform rigid or Miki treatment. At 1 kHz, refining 320 to 1280 triangles reduced relative complex backscatter error from 7.7% to 2.0% (rigid) and from 12.7% to 3.2% (Miki).

A second run used FORMA's actual flat diffuser generator (0.2 × 0.2 × 0.1 m, 2 × 2 cells, 1,234 nodes and 2,464 triangles). CPU/CUDA relative complex differences were below 5e-15. With normal incidence and a receiver at (0, 0, 1) m, the 1 kHz scattered pressure was 0.08838 + 0.05366i Pa for the all-rigid control and 0.02380 + 0.05779i Pa for the porous checkerboard. The panel and receiver positions were identical in both runs.

To reproduce the sphere targets use the negative-time expansion in Legendre polynomials. At radius a the scattered coefficient of degree n is
`-(k*j_n'(ka) - beta*j_n(ka)) / (k*h_n'(ka) - beta*h_n(ka))`
where h is the first-kind spherical Hankel function and beta is zero or `-i*rho*omega*Y`. Multiply by `(2n+1)*i^n*h_n(kr)*P_n(cos(theta))` and sum degrees 0 through 34. The gate uses r = 1 m, theta = pi, c = 343 m/s, rho = 1.21 kg/m³ and a 1 Pa incident wave. A finite flat panel is useful as a same-footprint control. Its reflected pressure is not the infinite-wall reflection coefficient because its edges diffract.

## Design requirements recorded during the feasibility study

The CPU and CUDA worker implementation is available in [BEAT Engine 0.12.0](releases/0.12.0.md). The list below records the original design and the downstream FORMA work.

1. **Wire contract.** Introduce a versioned exterior incident-plane-wave excitation with a finite unit propagation vector, reference point and pressure amplitude in Pa. Define scattered versus total pressure explicitly and preserve the existing excitation-by-observation array. Reuse the tagged wall treatment fields `model`, `thickness_m` and `flow_resistivity_pa_s_per_m2`. Validate tags, inputs, supported combinations and backend capability in the Python contract and Julia driver. Advertise support at worker startup. Start with full meshes, symmetry off, stationary rigid or Miki boundaries and no driven components.
2. **CPU assembly.** Use the dense reference to check the direct Burton–Miller path. At each trial face distribute its B coefficient into the three local pressure columns for the Robin term and accumulate B g into each incident column. Include singular and identity terms. Factor once per frequency. Cache geometry and receiver data across the sweep.
3. **CUDA assembly.** Apply the same update in device regular, singular and identity assembly, including row scaling. Preserve the existing multi-RHS solve and cancellation/cleanup paths. Check Float32 and Float64, both phasors and complex receivers against CPU. For a 1 m FORMA seed mesh with 14,690 pressure nodes and 29,376 faces, A alone costs 1.61 GiB and B another 3.22 GiB in complex Float32. The dense research face map alone costs another 3.22 GiB before any other operators or LU workspace. Use the fused or memory-bounded path for production and account for actual peak allocation before accepting the run.
4. **Worker and client qualification.** Exercise the normal worker transport, multi-frequency streaming, output axes, capability rejection and memory failures. Test a flat all-rigid panel, the identical checkerboard with porous patches and a curved candidate, then refine the mesh and receiver sampling. FORMA currently pins BEAT 0.7.0. After a qualified engine release, update the pin separately and have the diffuser build requests, decode complex pressure and score the same-footprint reference. Keep receiver distance explicit, or implement a qualified far-field output, before comparing angular diffusion to the aperture estimate. A receiver direction alone does not specify a finite observation point.

## Net power absorbed by the scatterer

Request `{"id":"absorbed","quantity":"exterior_absorbed_power","target_ids":[],"options":{}}` with a contract 3 incident-plane-wave solve on CPU or CUDA. The worker advertises this quantity in `optional_output_quantities`. It can be requested alone or alongside the receiver pressures. Each frequency returns one time-averaged power in watts per incident excitation, in request order, with axes `["excitation"]`. The standard complex array encoding uses a zero imaginary part.

BEAT integrates `0.5 Re(Y) |p_total|?` over the actual area of the treated faces. Here Y is the dimensional wall admittance for velocity into the material, and total pressure is the sum of the solved scattered trace and the incident trace at the mesh nodes. The triangle mass matrix integrates the squared magnitude of this piecewise-linear trace exactly. Rigid faces contribute zero.

For the normal-incidence FORMA panel, divide watts by `A_projected |p_incident,peak|? / (2 rho c)` to report absorption relative to the power incident on the footprint. Projected area is a package input. This finite-object normalization can exceed one and should be left unclipped.

## Mapping the BEAT outputs to FORMA objectives

Use identical frequencies, incident pressure, propagation direction, receivers and phase origin for the candidate and the flat rigid panel with the same footprint. Cache the control by this configuration and mesh identity. Score diffusion from the angular distribution of scattered intensity using the existing equal-solid-angle sampling. Verify convergence with receiver radius and sample count at the top of the band.

The mock backend also reports a mean of local plane-wave power reflection factors. A finite BEM panel produces edge diffraction, so squaring one receiver pressure does not recover that statistic. Define the production energy objective explicitly. One option is integrated scattered power into the front hemisphere divided by that of the equal-footprint rigid control. In the far field the constant spherical area, medium impedance and incident amplitude cancel in this ratio when both runs share the setup. Give this objective its own ID and units (dB relative to the control). For material absorption, request the net absorbed power described above.
