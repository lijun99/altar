(kinematic-inversion)=
# Kinematic Slip Inversion

## The kinematic source model

The kinematic source model infers how the slip evolved in time, not only its final value.

The fault, a rectangle, is divided into $N_{dd} \times N_{as}$ square patches (down dip, along
strike), and time into $N_t$ intervals. The slip function $\mathbf M_b(\vec\xi, t)$ ("big M") is

$$
\mathbf M_b(\vec\xi, t) = \mathbf D(\vec\xi)\, S\big(t - T_R(\vec\xi);\, T_r(\vec\xi)\big),
$$

where $\vec\xi$ labels the patch and

- $\mathbf D(\vec\xi)$ is the final slip, with its strike and dip components, the same as in the
  {doc}`static model <Static>`;
- $T_R(\vec\xi)$ is the time the rupture reaches the patch, from the solution of the eikonal
  equation by fast sweeping, given the hypocenter $\mathbf H_0$ and the rupture velocity
  $V_r(\vec\xi)$ (isotropic, and constant within each patch);
- $T_r(\vec\xi)$ is the rise time, the duration of the slip on the patch;
- $S(t; T_r)$ is the source time function, a triangle over $[0, T_r]$ with unit integral.

For smooth predictions, each patch is refined into an $N_{mesh} \times N_{mesh}$ grid to solve the
eikonal equation, and holds $N_{pt} \times N_{pt}$ source points, each with its own rupture time;
the slip rate of the patch is the mean of the source time functions of its points, so that it
slips over the time the front takes to cross it (see {ref}`the forward model <kinematic-forward>`).
The predicted data are then

$$
d^{pred}(\vec x, t) = \sum_{\vec\xi,\, t'} \mathcal G_b(\vec x, \vec\xi;\, t - t')\, \mathbf M_b(\vec\xi, t'),
$$

linear in $\mathbf M_b$ (though $\mathbf M_b$ itself is not linear in the parameters), where
$\mathcal G_b$ ("big G") are the kinematic Green's functions, from a source on a patch to an
observation at a time. They are computed beforehand, e.g. with the frequency-wavenumber
integration of [Zhu and Rivera](https://doi.org/10.1046/j.1365-246X.2002.01610.x), or with
[AXITRA](https://github.com/coutanto/axitra).

The parameters of the kinematic model are therefore

- the two components of the slip, $\mathbf D(\vec\xi)$: $2 N_{dd} N_{as}$ values;
- the rupture velocity $V_r(\vec\xi)$: $N_{dd} N_{as}$ values;
- the rise time $T_r(\vec\xi)$: $N_{dd} N_{as}$ values;
- the hypocenter $\mathbf H_0$: 2 values,

and the forward model takes two steps: $\mathbf M_b$ from the eikonal solver, then
$\mathbf d^{pred} = \mathcal G_b \mathbf M_b$.

```{note}
The kinematic model runs on the GPU (`job.gpus = 1`) or on the cpu (`job.gpus = 0`), where the
samples run in parallel threads (`OMP_NUM_THREADS`), with the same results to round-off; the GPU is
much faster for production runs. It provides the exact gradient of its data likelihood for HMC and
MALA, by the adjoint of its forward model: back through the source time functions, the
interpolation of the arrival times, and their fast sweeping and seeding.
```

## Joint static and kinematic inversion

The slips $\mathbf D(\vec\xi)$ are constrained by both the static and the kinematic data, so the
two models are usually solved together, as an *ensemble* of models sharing their parameters. The
joint posterior is

$$
P(\boldsymbol\theta_c, \boldsymbol\theta_s, \boldsymbol\theta_k | \mathbf d_s, \mathbf d_k)
\propto P(\boldsymbol\theta_c)\, P(\boldsymbol\theta_s)\, P(\boldsymbol\theta_k)\,
P(\mathbf d_s | \boldsymbol\theta_c, \boldsymbol\theta_s)\,
P(\mathbf d_k | \boldsymbol\theta_c, \boldsymbol\theta_k),
$$

where $\boldsymbol\theta_c$ are the parameters the models share, the slips;
$\boldsymbol\theta_s$ those of the static model only, e.g. InSAR ramps; and $\boldsymbol\theta_k$
those of the kinematic model only, the rise times, rupture velocities and hypocenter. Annealing
goes through the intermediate distributions

$$
P(\boldsymbol\theta_c)\, P(\boldsymbol\theta_s)\, P(\boldsymbol\theta_k)\,
P(\mathbf d_s | \boldsymbol\theta_c, \boldsymbol\theta_s)^{\beta_s}\,
P(\mathbf d_k | \boldsymbol\theta_c, \boldsymbol\theta_k)^{\beta_k},
$$

with two schemes:

- **non-cascading**: $\beta_s = \beta_k = \beta$ rise together from 0 to 1, and the COV scheduler
  weighs the samples by both likelihoods;
- **cascading**: first the static model alone is solved, for the posterior of
  $\boldsymbol\theta_c$ and $\boldsymbol\theta_s$; then the ensemble starts from those samples,
  with the static likelihood at full weight, $\beta_s = 1$, while $\beta_k$ rises from 0 to 1, the
  COV scheduler weighing the samples by the kinematic likelihood only.

The static inversion narrows the slips down, usually by a lot, so the cascading scheme converges
much faster, and is recommended whenever an expensive model, such as the kinematic one, is part of
the ensemble.

## The kinematic model

A configuration for the kinematic model alone, in the examples, `kinematic.pfg`:

```{literalinclude} ../../models/seismic/examples/kinematic.pfg
:language: none
:caption: kinematic.pfg (the model)
:start-at: "    ; the kinematic model"
:end-before: "    controller = altar.bayesian.catmip"
```

### Parameter sets

The kinematic model reads its parameters in this order: `strikeslip`, `dipslip`, `risetime`,
`rupturevelocity`, `hypocenter`, whatever the names of the parameter sets (`strikeslip` and
`dipslip` may be swapped, to match the Green's functions).

- `strikeslip` and `dipslip` are the slips, in m; they can start from the posterior of a static
  inversion, with a `preset` prep (see {doc}`Priors`), or from a distribution, as in the
  {doc}`static inversion <Static>`.
- `risetime` (in s) and `rupturevelocity` (in km/s) are positive, e.g. with uniform or truncated
  Gaussian priors.
- These four have one value per patch, the patches in the order
  $(as_0, dd_0), (as_0, dd_1), \ldots, (as_0, dd_{N_{dd}-1}), (as_1, dd_0), \ldots$: down dip first.
- `hypocenter` (in km) is the location of the hypocenter along strike, then down dip, measured from
  the **center** of patch $(as_0, dd_0)$, not from its corner. With different priors along the two
  directions, split it into two parameter sets, the along-strike one first.

`idx_map` can instead list the columns of the parameters, in the order above, when the model sees
more parameters than its own.

### Input files

`green`
: the kinematic Green's functions, of shape $(2 N_{dd} N_{as} N_t, N_{obs})$: for each time
  interval, component (strike, then dip), patch along strike and patch down dip, in this order,
  the Green's functions for all observations,

  ```none
  (t=0, strike, as_0, dd_0, obs_0), (t=0, strike, as_0, dd_0, obs_1), ..., (t=0, strike, as_0, dd_0, obs_{Nobs-1})
  (t=0, strike, as_0, dd_1, obs_0), ...
  ...
  (t=0, strike, as_{Nas-1}, dd_{Ndd-1}, obs_0), ...
  (t=0, dip, as_0, dd_0, obs_0), ...
  ...
  (t=1, strike, as_0, dd_0, obs_0), ...
  ...
  (t=Nt-1, dip, as_{Nas-1}, dd_{Ndd-1}, obs_0), ..., (t=Nt-1, dip, as_{Nas-1}, dd_{Ndd-1}, obs_{Nobs-1})
  ```

  which is the order of $\mathbf M_b$ in the forward model.

`dataobs.data_file`, `dataobs.cd_file` or `dataobs.cd_std`
: the observed data, and their covariance or a common standard deviation, as for the static
  model.

The files can be text, raw binary or HDF5, told by their suffix. The Green's functions of the
example, `9patch/kinematicG.gf.h5` (88 MB), are too large for the repository: those of each time
interval are the waveforms of the first delayed by one more interval, and
`python 9patch/make_green.py`, in the examples, makes them from these waveforms,
`9patch/kinematicG.waveforms.h5`.

### Settings

`Nas`, `Ndd`
: the number of patches along strike and down dip.

`Nmesh`
: the cells of the grid of the eikonal equation along each side of a patch.

`dsp`
: the length of a side of a patch, in km.

`Nt`, `dt`
: the number of time intervals, long enough to cover the rupture, and their length, in s.

`Npt`
: the source points along each side of a patch, $N_{pt} \times N_{pt}$ in all.

`t0s`
: a start time for each patch, added to the arrival time of the rupture; chosen well, they reduce
  the number of time intervals needed. By default 0.

`cp`, `cmu_file`, `kmu_file`
: the uncertainty of the Green's functions (see {doc}`StaticCp`); the kinematic kernels have the
  shape of the Green's functions.

(kinematic-forward)=
### The forward model

For each sample, the model computes $\mathbf M_b$ in four steps.

1. **Seeds.** The grid of the eikonal equation covers the fault padded by one patch on each side,
   $(N_{as}+2) N_{mesh} \times (N_{dd}+2) N_{mesh}$ cells of side $h = dsp/N_{mesh}$; the cells of
   the padding have the rupture velocity of the nearest patch. The cells within one cell of the
   hypocenter start at their straight-ray times, $r/V_r$, $r$ their distance to it; the others at
   times that grow steeply with the distance, $\big(r + 10 (r-h)^2/h\big)/V_r$, which the sweeps
   then lower. Unlike infinite times, these keep the arrival times differentiable in the
   hypocenter and the velocities.
2. **Fast sweeping.** One pass of four sweeps along the diagonals of the grid, one in each
   direction, updates each cell from the earlier of its two neighbors along strike, $a$, and of
   its two neighbors down dip, $b$, with $f = 1/V_r$ of its patch,

   $$
   T = \begin{cases}
   \min(a, b) + f h & \text{if } |a - b| \ge f h, \\
   \tfrac12 \big(a + b + \sqrt{2 f^2 h^2 - (a-b)^2}\big) & \text{otherwise},
   \end{cases}
   $$

   and keeps the earlier of the new and the old time. One pass is exact for a uniform velocity;
   strong contrasts, which make the front turn back, would need more.
3. **Source points.** The $N_{pt} \times N_{pt}$ source points of each patch are the centers of
   its sub-squares of side $dsp/N_{pt}$; their rupture times $T_q$ are interpolated bilinearly
   from the four nearest cells.
4. **Slip histories.** For patch $p$ and the time interval $i$, from $t_i = t_{0,p} + i\,dt$,

   $$
   c_i = \frac{dt}{N_{pt}^2} \sum_q S\big(t_i - T_q;\, T_{r,p}\big), \qquad
   \mathbf M_b(p, i) = \mathbf D_p\, c_i,
   $$

   with the source time function $S$ of unit area sampled at the start of the interval, by
   default, or integrated over it (see `integration` {ref}`below <kinematic-stf>`). $c_i$ is the
   share of the slip in the interval, $\sum_i c_i \approx 1$, and $\mathbf M_b(p, i)$ the slip of
   the patch in it, in m, as Green's functions of 1 m of slip in each interval, such as CSI's,
   expect.

   ```{note}
   Until November 2026, $\mathbf M_b$ held the slip rates, without the factor $dt$: with
   $dt = 1$ s the same, but with another $dt$, the slips of earlier runs are $dt$ times too large
   for Green's functions of 1 m of slip.
   ```

The gradient runs the same steps backward: the adjoints of the source time functions, of the
interpolation, of the sweeps, from the arrival times kept after each, and of the seeds.

## The kinematic model on triangular meshes

`altar.models.seismic.kinematicmesh` is the same source model on a fault meshed with triangles,
planar or curved, e.g. by CSI's `TriangularPatchesKin`. The rupture front spreads from the
hypocenter by the fast iterative method, on a mesh refined from the patches, and each patch slips
at its source points, each from the moment the front reaches it. Its parameters are the two slips
and the rise time of each patch, a rupture velocity per patch or per group of patches, and the
hypocenter, along strike and down dip in the surface coordinates of the mesh; like the model on
rectangles, it runs on the GPU or the cpu, with the exact gradient.

`mesh`
: the patches, an `.h5` file as CSI's `saveKinematic` writes it: `vertices` (km, depth positive),
  their surface coordinates `uv`, the `faces`, and the source points of each patch,
  `sources/uv` and `sources/patch`, the same number for every patch: $N_{pt} \times N_{pt}$ with
  CSI's `setSourcePoints(Npt)`.

`Nmesh`
: the triangles of the mesh of the arrival times along each edge of a patch; default 10. Its
  former name, `refine`, still works.

`velocity_groups`
: a dataset of `mesh` with the group of each patch, numbered from 0; the patches of a group share
  one rupture velocity. By default, a velocity per patch.

`green`, `Nt`, `dt`, `t0s`
: as for the model on rectangles; the rows of the Green's functions are the time intervals, then
  the two slips, then the patches.

### The forward model on triangles

The same four steps, on a mesh of triangles. Each edge of a patch is cut into $N_{mesh}$ equal
segments, and the lines through their ends parallel to the edges cut the patch into $N_{mesh}^2$
equal triangles, $N_{mesh}(N_{mesh}+1)/2$ pointing as the patch and $N_{mesh}(N_{mesh}-1)/2$
upside down; the vertices on the edges that patches, or faults that meet, share are merged.

1. **Seeds.** The hypocenter is mapped from the surface coordinates onto the fault, through the
   affine map of the patch that holds it. The vertices near it start at their straight-ray
   times in space, with the fastest velocity of their patches, rising steeply past one spacing
   of the mesh as on rectangles; the others, at a cap.
2. **The fast iterative method.** The active vertices, at first the seeds, update from each of
   their triangles, with the velocity of its patch, and keep the earliest time; the neighbors of
   a vertex whose time drops become active, until a pass changes nothing.
3. **Source points.** CSI's `setSourcePoints(Npt)` cuts each patch the same way, into $N_{pt}^2$
   sub-triangles, and places a source point at the centroid of each; the sub-triangles have the
   same area, so the points share the slip of the patch equally. Their rupture times are
   interpolated linearly in the triangles of the mesh that hold them.
4. **Slip histories.** As on rectangles, the mean over the $N_{pt}^2$ source points of each patch.

### Choosing Nmesh, Npt and dt

With $L$ the size of a patch, $V_r$ the rupture velocity, $T_{r,min}$ the shortest rise time of the
prior, and $f_{max}$ the highest frequency of the data, for both models:

`dt`
: no longer than about $T_{r,min}/2$ with `integration = sample`, the default: the source time
  functions are sampled at the start of each interval, and an interval as long as the rise time
  misses the shape of the function and its area; `step` or `bin` keep the area at any $dt$. With
  Green's functions of a source time function $2\,dt$ long, as CSI's, $dt \approx 1/(4 f_{max})$
  keeps the band of the data; shorter adds columns to $\mathcal G_b$, but no information. It must
  be a multiple of the sampling of the Green's functions.

`Nt`
: enough for $N_t\, dt$ to cover the latest rupture time, the longest rise time and the start
  times `t0s`; the cost of $\mathcal G_b \mathbf M_b$ grows with it.

`Npt`
: neighboring source points start about $L/(N_{pt} V_r)$ apart; when that is under about
  $T_{r,min}/2$, their source time functions overlap into a smooth slip rate of the patch,
  $N_{pt} \gtrsim 2L/(V_r T_{r,min})$. Once it is under $dt$ too, more points change little. The
  model costs little more with more points, but Green's functions that sum the point sources of
  each patch, as CSI's with `points=True`, cost $N_{pt}^2$ sources a patch.

`Nmesh`
: the error of the arrival times shrinks with the spacing of the mesh, $L/N_{mesh}$; the cost grows
  as $N_{mesh}^2$ on rectangles, closer to $N_{mesh}^3$ on triangles. At least $2 N_{pt}$, so that
  the times of neighboring source points differ by more than the error. To check it, compare the
  rupture times at $N_{mesh}$ and $2 N_{mesh}$, e.g. with `SlipHistory.arrivals` or CSI's
  `computeRuptureTimes`: if they differ by much less than $dt$, $N_{mesh}$ is enough. On the
  gmsh mesh of the Slab2 tutorial, those at 10 are 0.14 s later than at 40 on average, 0.30 s at
  most. Make the synthetics with the same `Nmesh` in CSI as in AlTar.

(kinematic-stf)=
### The source time function

Both kinematic models release the slip of each source point over its rise time $T_r$ with a source
time function of unit area:

`stf`
: `triangle`, the default, or `cosine`, a raised cosine, $(1 - \cos 2\pi s/T_r)/T_r$, smooth.

`peak`
: where the triangle peaks, as a fraction of the rise time: 0.5, the default, for a symmetric
  triangle; less for a fast rise and a slow decay, closer to the slip rates of dynamic ruptures.

`integration`
: how each time interval gets it, with $V(s)$ the slip of a source point by $s$ after its onset,
  a fraction of its slip, and $c_i$ the mean over the source points:
  - `sample`, the default: the slip rate at the start of the interval, times $dt$. In all, a source
    point releases from 0 to $2\,dt/T_r$ times its slip for $T_r \le dt$, by when its front
    arrives in the interval; for longer rise times the error shrinks, but is exact only at some
    ratios, e.g. the symmetric triangle at $T_r = 2\,dt$: $\pm 11\,\%$ at $3\,dt$, $\pm 4\,\%$ at
    $5\,dt$. The source points of a patch average some of it out.
  - `step`: the slip released in the interval, exactly, $V(t_{i+1} - T_q) - V(t_i - T_q)$, for any
    rise time and at about the same cost. With Green's functions of a step in slip, as for static
    displacements, where the slip of interval $i$ moves the data of interval $i$ on, the data of
    interval $i$ are then the displacements at its end.
  - `bin`: for such Green's functions and data averaged over each interval, e.g. GNSS positions
    binned over $dt$: the change of the average of $V$ over the interval from that over the one
    before, $\bar V_i - \bar V_{i-1}$, so that the data of interval $i$ are the average over it;
    with `step`, they would be half an interval late. In single precision it loses accuracy for
    rise times much longer than $dt$, about $10^{-5}$ of the slip at $T_r = 30\,dt$.

  Slip before the start time of a patch, $t_{0,p}$, is left out in all three.

With waveforms bandpassed at periods longer than the rise times, the data constrain the time of
each patch's slip better than its shape; the shape matters with broadband records.

### Time shifts of the stations

Errors of the velocity model shift the arrivals at each station, and a model without them would
absorb the shifts in the hypocenter, the rupture velocities and the slips. A time shift per
station, a parameter set of its own sampled with the others, takes them up instead:

`shifts`
: the number of stations; their shifts, in s, positive later, are the last `shifts` parameters
  of the model. 0, the default, for none.

`traces`
: the traces of each station, e.g. its three components, which share its shift; default 3.

`sampling`
: the sampling interval of the traces, in s; by default `dt`.

The observations must be the traces of the stations, station by station, each trace the same
length; each is shifted by cubic interpolation, with zeros beyond its ends. The data covariance
must be a constant, `dataobs.cd_std`. In an ensemble:

```none
psets_list = [across, parallel, risetime, rupturevelocity, hypo_strike, hypo_dip, shift]
psets:
    shift = contiguous
    shift:
        count = 18
        prior = gaussian
        prior.sigma = 3
models:
    kinematic:
        psets_list = [across, parallel, risetime, rupturevelocity, hypo_strike, hypo_dip, shift]
        shifts = 18
        traces = 3
```

On a synthetic whose records were delayed by up to 4.6 s, the inversion without shifts collapsed
on a wrong model; with them, it recovered the slip, the hypocenter and the velocities as well as
from the undelayed records, and the delays to 0.1 s.

### Arrival times

`altar.models.seismic.arrivals` fits the arrival times of a phase, e.g. P picks, from the
hypocenter on the mesh: it maps the hypocenter from the surface coordinates into space through its
triangle, and computes the travel times along straight rays in a homogeneous medium, or from a
table. In an ensemble with the kinematic model, the two share the hypocenter, which the picks pin
down apart from the rupture velocities, its common trade-off with them:

```none
models:
    arrivals = altar.models.seismic.arrivals
    arrivals:
        cascaded = True
        psets_list = [hypo_strike, hypo_dip]
        mesh = mesh.h5
        stations = stations.txt
        velocity = 6.5
        dataobs:
            observations = 18
            data_file = picks.h5
            cd_std = 0.2
```

`mesh`
: the mesh of the kinematic model.

`stations`
: the station of each pick, x and y in km in the frame of the mesh, and optionally its elevation;
  a text or an `.h5` file.

`velocity`
: the velocity of the phase along straight rays, in km/s; default 6.

`table`
: an `.h5` file with the travel times, `times`, on the grid of `depths` and `distances` (km), for a
  layered earth; it overrides `velocity`.

`origin`
: the time of the origin of the rupture in the time of the picks, in s; default 0.

### Slip histories outside of AlTar

`SlipHistory`, in `altar.models.seismic.history`, makes the slip histories of the model on
triangles without an application, e.g. for synthetics or least squares in other programs, such
as CSI's `TriangularPatchesKin.castbigM`. It runs the compiled model on the cpu:

```python
from altar.models.seismic.history import SlipHistory

history = SlipHistory(vertices, faces, uv, sources, patches, Nt=85, dt=1.0, Nmesh=10,
                      stf="triangle", peak=0.5, integration="sample")
Mb = history(slip, risetime, velocity, hypocenter)        # Nt x 2 x patches
onsets, times = history.arrivals(velocity, hypocenter)    # at the source points, at the vertices
```

The `slip` of each patch is along the two rakes of the Green's functions (patches x 2), the rise
times and rupture velocities one per patch, and the hypocenter in surface coordinates; with a
leading axis on each, it computes a batch of models at once. The data are then the big G times
`Mb`, raveled.

(kinematic-cascaded)=
## The cascaded inversion

The example, `cascaded.pfg`, sets up the ensemble:

```{literalinclude} ../../models/seismic/examples/cascaded.pfg
:language: none
:caption: cascaded.pfg (the model)
:start-at: "    ; an ensemble of models sharing one set of parameters"
:end-before: "    controller = altar.bayesian.catmip"
```

The model is an ensemble, `altar.models.ensemble`, which owns the parameter sets: it draws the
initial samples and evaluates the priors. Each of its `models` names, in its own `psets_list`, the
parameter sets it uses, in the order it expects them, and computes its data likelihood from those
columns and its own data. A model with `cascaded = True` contributes at $\beta = 1$ throughout;
the others are annealed. Otherwise each model is configured as when it runs alone.

The ensemble has no `patches` setting of its own: `patches = 9` there only defines a value that the
counts of the parameter sets and `t0s` refer to as `{slipmodel.model.patches}`. Without it, write
the counts out instead.

For the cascading scheme:

1. Run the static inversion:

   ```bash
   slipmodel.plexus sample --config=static.pfg
   ```

   which saves its posterior to `results/static/step_final.h5`.
2. Point the `preset` preps of the slips to it (the example uses `9patch/theta_cascaded.h5`, a
   static posterior that comes with it):

   ```none
   strikeslip:
       prep = preset
       prep.input_file = results/static/step_final.h5
       prep.dataset = ParameterSets/strikeslip
   ```

   With fewer static samples than chains, the samples are reused.
3. Run the ensemble:

   ```bash
   slipmodel.plexus sample --config=cascaded.pfg
   ```

   which saves its results to `results/cascaded`.

For the non-cascading scheme, skip the static inversion: set `cascaded = False` for the static
model too, and draw the slips from distributions rather than `preset`, e.g. as in `static.pfg`. It
usually takes many more steps to converge.

### Slips as a magnitude and a rake

The two slips of each patch can be sampled as a magnitude and a rake instead, with the ensemble's
`polar`: its parameter sets of the magnitudes and of the rakes, in degrees from the first
direction, then the names the models use for the two components, which the ensemble computes,
magnitude $\cos$(rake) and magnitude $\sin$(rake):

```none
model = altar.models.ensemble
model:
    polar = [magnitude, rake, parallel, across]
    psets_list = [magnitude, rake, risetime, rupturevelocity, hypo_strike, hypo_dip]
    psets:
        magnitude:
            prior = uniform
            prior.support = (0, 15)
            prior.reparameterize = True
        rake:
            prior = gaussian
            prior.mean = 0
            prior.sigma = 20
    models:
        static:
            psets_list = [across, parallel]
        kinematic:
            psets_list = [across, parallel, risetime, rupturevelocity, hypo_strike, hypo_dip]
```

A prior on the rake ties the slip across the main direction to the magnitude, where independent
priors on the two components give every patch the same spread across it, however little it
slips; the magnitude, and the moment from it, are then no longer inflated by that spread. On a
synthetic of the Pedernales earthquake, the moment magnitude from the slips came out 0.06 too
large with independent components and 0.01 with polar slips, the error of the slips halved, and
the evidence favored the polar slips. A static model alone takes polar slips as the single model
of an ensemble.

#### Choosing the rake's prior

Where its center comes from: the direction the fault is expected to slip.

- On a subduction interface, the plate convergence from a plate motion model (MORVEL, GSRM),
  projected onto each patch; the first direction of the Green's functions usually already follows
  it (csi's `convergenceRakes`), and the mean is then 0.
- On a strike-slip or crustal fault, pure strike slip along the trace, or the rake of the event's
  moment tensor (W phase, GCMT).

What sets its standard deviation: how far a patch may turn from that center.

- The scatter of the slip vectors of earlier events on the same fault, e.g. the interplate thrust
  mechanisms of GCMT around the rupture; on many megathrusts it is 10° to 20°.
- The obliquity of the convergence: where it is oblique, part of it may be taken up by a
  strike-slip fault in the forearc, and the interface slips off the convergence; shift the mean or
  widen the sd (30° or more).
- The event's own moment tensor: its rake against the center is a lower bound on the spread to
  allow.
- What the data resolve: where the fault slips a lot, the data set its rake and the sd matters
  little; where it barely slips, its rake is the prior's.

The slip across the center that the prior allows grows with the magnitude, about 0.34 m per meter
of slip at 20°, a few centimeters on a patch that slips 0.1 m. Run two or three sds, e.g. 10°, 20°
and 40°: with the same data, their evidences compare them, and a slip or rake that moves with them
is set by the prior, not by the data. The 20° above is generous for the Pedernales synthetic,
whose rakes stay within a few degrees of the convergence where it slips.

```{note}
Run the cascaded example in double precision (`job.gpuprecision = float64`, as it is set). In
single precision, its acceptance rate drops to zero part way through the annealing, and the run
stops when the covariance of the samples becomes singular; the kinematic model alone runs fine in
single precision.
```

### The noise scale of each data set

The covariance of each data set fixes its weight against the others. When it is uncertain, e.g.
the errors of the earth model in the waveforms against those of the InSAR, the ensemble can sample
a scale for it with `noise`: per model, a parameter set of one parameter $h$, used by no model,
that scales its covariance by $e^{2h}$, its standard deviations by $e^h$:

```none
model = altar.models.ensemble
model:
    psets_list = [strikeslip, dipslip, risetime, rupturevelocity, hypo_strike, hypo_dip, h_static, h_kinematic]
    noise:
        static = h_static
        kinematic = h_kinematic
    psets:
        h_static = contiguous
        h_kinematic = contiguous
        h_static:
            count = 1
            prior = gaussian
            prior.mean = 0
            prior.sigma = 1
        h_kinematic:
            count = 1
            prior = gaussian
            prior.mean = 0
            prior.sigma = 1
```

With $N$ observations and $\chi^2$ under its covariance, a model's data likelihood becomes
$c - N h - e^{-2h} \chi^2 / 2$, so $h$ settles near $\frac{1}{2} \log(\chi^2 / N)$: a data set
the model fits worse than its covariance says gets a larger $h$ and less weight. The scale
applies to the covariance in effect, $C_d$ or $C_\chi = C_d + C_p$ with a model uncertainty. A
gaussian prior on $h$ needs no reparameterization for HMC; a uniform one does. With HMC, the
gradient by $h$ takes a forward run of the model beyond its own gradient. The `optimize` action
takes the noise scales as fixed values: list them in its `fixed`.

On a synthetic of GPS and InSAR on a curved slab, with the InSAR noise three times the standard
deviation its covariance stated, the stated covariances let the InSAR warp the slips: their error
was 1.8 times that of a run with the true standard deviations, and only 78% of them were within
one standard deviation of the truth, against 99%. With a noise scale per data set, $h$ came out
$1.05 \pm 0.08$ for the InSAR, against $\log 3 = 1.10$, and $-0.07 \pm 0.10$ for the GPS, and
the slips were as good as with the true standard deviations. The evidence favored the scales over
the stated covariances by 117, and the true covariances over the scales by 23, the price of two
more parameters.

(kinematic-datakron)=
### Data correlated in space and time

Binned GNSS time series have noise correlated between stations and between bins: a common level,
a random walk from the reference before the event, an exponentially correlated term. With
`dataobs = altar.data.datakron`, the covariance is separable per component $c$ (east, north, up),

$$
\mathrm{Cov}(x_{c,s,i},\, x_{c,s',j}) = S_c[s, s']\, R_c[i, j],
\qquad C_d = \mathrm{blockdiag}_c\,(S_c \otimes R_c),
$$

$S_c$ the covariance of the stations and $R_c$ that of the bins, with no correlation between
components. The data are whitened with the Cholesky factors of $S_c$ and $R_c$, $L_S^{-1} X_c
L_R^{-T}$ for the stations x bins $X_c$ of each component, and the static and kinematic models
whiten their Green's functions with them once, at the start; $C_d$ itself is never formed. For a
window of 108 stations and 24 bins, 7776 observations, whitening the big G of 317 patches and 30
time steps takes about 3 s on a laptop, against 24 s with the dense factor, which takes 0.5 GB.

```none
dataobs = altar.data.datakron
dataobs:
    observations = 7776            # components x stations x bins
    data_file = data.h5
    noise_file = noise.h5          # S, (components, stations, stations); R, (components, bins, bins)
```

The observations, and the columns of the Green's functions, are ordered by component, then
station, then bin, the bin fastest. `spatial_dataset` and `temporal_dataset` name the datasets
of $S$ and $R$ in `noise_file`, `S` and `R` by default. `fit_separable` in sse_toolkit fits them
to quiet windows of the records, binned as the data; its `NoiseModel` holds them as `S` and `R`.

`datakron` takes no mask: fill the missing bins, e.g. by interpolation in time, or leave out the
stations with long gaps first. Nor does it take a model uncertainty $C_p$, or the time shifts of
the stations, which need a constant covariance. `merge_cd_with_data` works as with `datal2`; on
cuda the data are always merged.

(kinematic-gaussian-slip)=
## Gaussian slip integrated out

For static displacements binned in time, e.g. GNSS during a slow slip event, the data are linear
in the slips once the rupture fronts are fixed, $\mathbf d = A(\theta)\, \mathbf m$: the static
Green's functions of each patch, times the slip it has released by each bin. With a gaussian
prior on the slips, $\mathbf m \sim N(0, \sigma^2 C_0)$, and gaussian noise, the slips integrate
out in closed form, and `altar.models.seismic.kinematicgaussianslip` samples the fronts alone, a
handful of parameters, by their marginal likelihood

$$
\log p(\mathbf d \mid \theta) = -\tfrac12 \big(\mathbf d^T C_d^{-1} \mathbf d
- \mathbf b^T P^{-1} \mathbf b + \log|P| + \log|\sigma^2 C_0| + \log|C_d| + n \log 2\pi\big),
\qquad P = (\sigma^2 C_0)^{-1} + A^T C_d^{-1} A, \quad \mathbf b = A^T C_d^{-1} \mathbf d,
$$

computed per component from the factors of $S_c$ and $R_c$ (see {ref}`above <kinematic-datakron>`),
without forming $A$. The slips given the data and a front are $N(P^{-1}\mathbf b, P^{-1})$, drawn
exactly after the run. The annealing also gives the evidence, for choosing between numbers of
nucleation points, of rise times, or noise models.

```{caution}
The slips integrate out only under a **gaussian prior of mean zero**, truncated at most to
positive slips (`positive`, below). Other bounds, the magnitude and rake of polar slips, or a
moment prior have no closed form: sample the slips with `kinematicmesh` for those. Without
`positive`, a zero-mean prior also lets patches slip backward, which cancels part
of the forward moment: in sse_toolkit's tests on 51 synthetic slow slip events, the net moment
of the slips came out at 0.67 of the truth, while their forward part was 0.99 of it. Check
moments on synthetics like the event before trusting them.
```

The fronts start from one or more nucleation points, each with its hypocenter, origin time and
rupture velocity; each patch slips once, at the earliest of its arrivals, over its rise time,
with the source time function of the kinematic models, averaged over each bin
(`integration = bin`, the default, for binned data) or at its end (`step`). The arrival times
are those of the fast iterative method on the mesh, `Nmesh` as for `kinematicmesh`.

```none
model = altar.models.seismic.kinematicgaussianslip
model:
    mesh = mesh.h5                 # the patches and their source points, as for kinematicmesh
    green = static.gf.h5           # (2 patches, components x stations): strike slips, then dip slips
    components = 3
    bins = 24
    dt = 2.0                       # the length of a bin, in the units of the times
    slip_sigma = 0.02              # sigma, unless sampled, see slip_scale
    dataobs = altar.data.datakron  # or altar.data.datal2 with a constant cd_std
    psets_list = [risetime, rupturevelocity, hypocenter, origin]
```

Its parameter sets, by name:

`risetime`
: one, the same for all the patches; one per patch; or one per group of patches, numbered from
  0 in the dataset `rise_groups` of the mesh.

`rupturevelocity`, `origin`
: one per nucleation point; the origin times in the time of the bins, the first starting at 0.
  With one nucleation point at a known time, leave `origin` out of `psets_list` and set the
  model's `origin` instead: a parameter pinned by a narrow prior makes almost every proposal of
  CATMIP fall outside it, and the chains stall.

`hypocenter`
: two per nucleation point, along strike and down dip in the surface coordinates of the mesh.

With `slip_scale` naming a parameter set of one parameter, $\log_{10}\sigma$ is sampled too;
`cm_file` gives $C_0$, (2 patches x 2 patches), e.g. correlated slips, the identity by default.
Samples whose origins are out of order, the nucleation points being interchangeable, or with a
hypocenter off the mesh are rejected. A nucleation point whose front starts after the window,
or repeats another, gives the likelihood of the model without it, exactly.

On a synthetic of 24 patches, each with its rise time, the posterior of the front and of the
slips, and the evidence, matched those of `kinematicmesh`, which samples the 48 slips with the
front, with CATMIP and with CATMIP-HMC: the means of the slips within 0.05 of their standard
deviations, the evidences within 2 nats.

### Positive slips

`positive = strike`, `dip` or `both` bounds those slips below by 0, their gaussian prior truncated.
The likelihood is then the gaussian one times the ratio of the probabilities of the box, the
bounded slips non-negative, under the posterior and under the prior,

$$
p(\mathbf d \mid \theta) = N_{\text{marg}}(\mathbf d \mid \theta)\,
\frac{\Pr(\mathbf m_+ \ge 0 \mid \mathbf d, \theta)}{\Pr(\mathbf m_+ \ge 0)},
$$

the posterior's estimated by GHK on the Cholesky factor of $P$, with `ghk_paths` (256) scrambled
Sobol points fixed by `ghk_seed`, so the likelihood is a smooth, deterministic function of the
front. Against a 24-dimensional Genz integration, 256 paths are within 0.01 nats. The evidence
is biased low by a fraction of a nat, from the log of the GHK average: 0.37 nats with 256 paths
on the synthetic below, 0.02 with 4096. The slips are drawn by resampling the GHK paths, the free
slips from their gaussian conditional.

On the synthetic above with positive dip slips, the fronts and slips matched those of
`kinematicmesh` with the dip slips under `tgaussian`, with CATMIP and CATMIP-HMC: the means of the
slips within 0.1 of their standard deviations, the evidence of 4096 paths within 0.02 nats of
CATMIP-HMC's.

### Static data

Static displacements observed after all the slip, e.g. InSAR or GNSS offsets spanning the event,
see the same slips, $\mathbf d_s = G_s \mathbf m + R\,\mathbf r$, whatever the fronts, with $\mathbf r$
the ramps of the interferograms, if any. They join the likelihood exactly: they add constants to
$P$ and $\mathbf b$, and to the log likelihood

$$
-\tfrac12 \big(\mathbf d_s^T W \mathbf d_s + \log|C_s| + \log|R^T C_s^{-1} R|
+ (n_s - n_r) \log 2\pi\big), \qquad
W = C_s^{-1} - C_s^{-1} R\,(R^T C_s^{-1} R)^{-1} R^T C_s^{-1},
$$

the ramps integrated out under a flat prior, with $W$ in place of $C_s^{-1}$ in the constants. This
is the {ref}`cascaded inversion <kinematic-cascaded>` done exactly: with a gaussian prior, the
posterior of the slips given the static data is gaussian, the prior of the kinematic data, so
neither a static run, an ensemble, nor an annealing of the static likelihood is needed, and the
evidence is that of both data sets. They cost nothing per sample, on the cpu or the GPU.

```none
model:
    static_data = altar.data.datal2  # with a cd_file, or a constant cd_std; no mask
    static_data:
        observations = 1200
        data_file = insar.h5
        cd_file = insar.cd.h5
    static_green = static.gf.h5      # (observations, 2 patches + ramps), as the static model's
    static_ramps = 3                 # its last columns, integrated out; 0 by default
```

`static_green` is laid out as the static model's (see {doc}`Static`): the strike slips of the
patches, their dip slips, then the ramps, so the files of a static inversion serve as they are.
The static data must be of the slips of the kinematic window only, all done by their epoch: no
afterslip, postseismic or interseismic motion of other times, which would be fit by the slips of
the event. Their ramps have a flat prior: the evidence is then defined up to a constant, fine
for comparing models with the same ramps. `forward_problem` adds the static data of the mean slips,
`static`, with the ramps that fit them best, `ramps`. With positive slips, the static data narrow
the posterior, and GHK converges slower: on the tests, 4096 paths were 0.01-0.04 nats off a Genz
integration, against 0.002 with the kinematic data alone; raise `ghk_paths` for evidences.

After a run, `model.draw_slips(theta, rng, count)` draws the slips of the samples given the data,
and `forward_problem` gives the mean slips, their data and the slip fractions of the patches.
The model has no gradient, for HMC or MALA: sample it with CATMIP. The noise is that of
`datakron`, or a constant `cd_std`, without a mask.

It runs on the GPU (`job.gpus = 1`), not embedded in a cascade. In double precision
(`job.gpuprecision = float64`) its likelihoods are the cpu's to round-off. With
`job.gpuprecision = float32`, the samples, the arrival times and the likelihoods are in single
precision, and `solve_precision` sets that of the slip fractions, the systems $P$, their Cholesky
factors and GHK: `float64` (the default) or `float32`. The sums of the likelihood are in double
either way.

```none
job.gpuprecision = float32
model.solve_precision = float64    # or float32, on GPUs with little double precision throughput
```

On 320 patches, 3 x 108 x 24 data and 1024 samples on an RTX PRO 6000, against the cpu at the
same samples: with float64 solves, the likelihoods were within 1e-3 nats, the rounding of a
float32 likelihood of 1.6e4, in 0.14 s; with float32 solves, 3 times faster, the error grows with
the condition number of $P$: 5e-3 nats at 4e4, and 0.2 nats at 4e6, with smooth Green's
functions. Use float32 solves only where $P$ is well conditioned, and check against float64 on a
few samples first.

On the cpu, launch with `OPENBLAS_NUM_THREADS=1` (or `MKL_NUM_THREADS=1`): the samples of each task are then split
over `OMP_NUM_THREADS` threads, or all its cpus, with `job.tasks` MPI tasks for more; e.g. 4
tasks of 12 threads on 48 free cores. Otherwise the BLAS threads each small system itself, which
scales poorly, and stalls on a machine whose cores are busy. The likelihoods of 1024
samples of 320 patches, 3 x 108 x 24 data, took 0.33 s (gaussian slips) and 0.47 s (positive dip
slips) on a V100, and 2.7 s and 8.7 s on 48 threads of a 64-core cpu.

## The check against the data

```bash
slipmodel.plexus forward --config=cascaded.pfg
```

runs the {ref}`forward check <forward-check>` for each model of the ensemble, on its own data:
the report, and the groups of the output file, `static/` and `kinematic/`, are per model. For the
kinematic model, the output also holds the slip history `Mb`, for the mean model and as the mean
and the standard deviation over the samples, e.g. to animate the rupture; it is arranged as the
rows of the Green's functions, $[N_t][2][N_{as}][N_{dd}]$, the last index running fastest.

`utils/meanModelKinematic.py` prints and saves the mean and the standard deviation of the
parameters of `step_final.h5`, like its {doc}`static counterpart <Static>`.
