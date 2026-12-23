//! Orthographic raster-tile capture: the deterministic top-down frame, the offscreen render
//! target, and the batch driver that renders every chunk and layer from one pack load.
//!
//! See `docs/periscope/ortho-capture.md`. The accepted Periscope tiles are the contract, so every quantity
//! here is taken from `tool/raster_maps/blender/render_chunk.py` and the scripts around it rather
//! than chosen, and malformed input is refused rather than approximated: a capture that quietly
//! framed the wrong square would be compared against those tiles as if it were valid.

use bevy::camera::{OrthographicProjection, Projection, RenderTarget};
use bevy::prelude::*;
use bevy::render::render_resource::{TextureFormat, TextureUsages};
use bevy::tasks::{block_on, futures_lite::future, IoTaskPool, Task};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[path = "ortho_relief.rs"]
mod relief;

/// A deterministic top-down orthographic chunk frame, mirroring the Blender raster renderer's
/// camera (`_camera` in periscope `tool/raster_maps/blender/render_chunk.py`) so an Atlas capture
/// and a Blender render of the same chunk cover an identical world square.
///
/// COORDINATES: the fields hold GAME XZ, the space a map definition's `frame` is written in and
/// `render_chunk.py` takes on its command line. Pack space -- which IS Atlas world space -- negates
/// X: periscope `detect_floors.py::pack_to_game_xz` is `(-pack_x, pack_z)`. The conversion happens
/// once, in `camera()`, so no caller has to carry the sign.
#[derive(Clone, Copy, Debug)]
pub struct OrthoCapture {
    /// Square centre in game XZ.
    pub center: Vec2,
    /// Square side in metres (Blender's `ortho_scale`).
    pub span: f32,
    /// Game-XZ unit vector drawn rightward in the raster (a map definition's `frame.rightWorld`).
    pub right: Vec2,
    /// Game-XZ unit vector drawn downward in the raster (`frame.downWorld`).
    pub down: Vec2,
    /// `--minimum-height`: hide geometry below this world Y. The cut plan's
    /// `minimumHeightMetres`, which `render_floor_chunk.py` passes for every level above the
    /// ground floor and omits on the ground floor itself. None = down to the pack's floor.
    pub min_y: Option<f32>,
    /// `--cut-height`: hide geometry above this world Y (`cutHeightMetres`). None = up to the
    /// pack's ceiling, which is the uncut base pass.
    pub cut_y: Option<f32>,
}

impl OrthoCapture {
    /// Validate a frame. The one gate every source goes through (`EFT_ORTHO` and the batch file
    /// alike) so the two can never drift in what they accept.
    pub fn new(
        center: Vec2,
        span: f32,
        right: Vec2,
        down: Vec2,
        min_y: Option<f32>,
        cut_y: Option<f32>,
    ) -> Result<Self, String> {
        if !(span > 0.0) || !span.is_finite() {
            return Err(format!("span must be a positive number of metres (got {span})"));
        }
        if !center.is_finite() {
            return Err(format!("centre must be finite (got {center:?})"));
        }
        // The same orthonormal top-left image frame `render_chunk.py` enforces (determinant -1). A
        // skewed, non-unit or right-handed pair would shear, rescale or mirror the capture.
        let det = right.x * down.y - right.y * down.x;
        if (right.length() - 1.0).abs() > 1.0e-4
            || (down.length() - 1.0).abs() > 1.0e-4
            || right.dot(down).abs() > 1.0e-4
            || (det + 1.0).abs() > 1.0e-4
        {
            return Err(format!(
                "right/down must be orthogonal unit vectors forming a top-left frame \
                 (determinant -1, got {det})"
            ));
        }
        for (name, v) in [("minY", min_y), ("cutY", cut_y)] {
            if let Some(v) = v {
                if !v.is_finite() {
                    return Err(format!("{name} must be finite (got {v})"));
                }
            }
        }
        if let (Some(lo), Some(hi)) = (min_y, cut_y) {
            if lo > hi {
                return Err(format!("minY {lo} is above cutY {hi}: the slab is empty"));
            }
        }
        Ok(Self { center, span, right, down, min_y, cut_y })
    }

    /// The frame in Atlas world (= pack) space: centre, and the raster's right/down directions.
    pub fn pack_frame(&self) -> (Vec2, Vec2, Vec2) {
        let to_pack = |v: Vec2| Vec2::new(-v.x, v.y);
        (to_pack(self.center), to_pack(self.right), to_pack(self.down))
    }

    /// Camera pose + projection for a pack's vertical bounds, matching `_camera`: the eye sits 25 m
    /// above the taller of the pack top and the cut, and the clip range covers exactly the visible
    /// slab, so an ortho depth buffer spends no precision on empty air above the cut.
    ///
    /// The near plane AT the cut is what makes the cut a per-pixel truth rather than a per-object
    /// one, and it is why no fragment discard is needed: Blender clips the same way (`clip_start =
    /// camera_height - visible_top - 0.05`).
    pub fn camera(&self, min_y: f32, max_y: f32) -> (Transform, Projection) {
        let (eye_y, near, far) = self.clip(min_y, max_y);
        let (center, right, down) = self.pack_frame();
        // Camera basis: +X along the raster's right, +Y along the raster's UP (= -down), so -Z (the
        // Bevy view direction) comes out as world -Y and the capture looks straight down. Negating
        // one axis in the game->pack conversion flips handedness, so the determinant checked on the
        // input (-1, a top-left image frame) is +1 here; [x, y, x cross y] is a rotation either way.
        let x = Vec3::new(right.x, 0.0, right.y);
        let y = Vec3::new(-down.x, 0.0, -down.y);
        let tf = Transform::from_translation(Vec3::new(center.x, eye_y, center.y))
            .with_rotation(Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y))));
        let proj = Projection::Orthographic(OrthographicProjection {
            // Fixed (not WindowSize/FixedVertical): the square must cover `span` metres whatever
            // the viewport is, or the capture would silently rescale against the baseline.
            scaling_mode: bevy::camera::ScalingMode::Fixed { width: self.span, height: self.span },
            near,
            far,
            ..OrthographicProjection::default_3d()
        });
        (tf, proj)
    }

    /// Eye height and near/far distances of [`Self::camera`].
    pub fn clip(&self, min_y: f32, max_y: f32) -> (f32, f32, f32) {
        let visible_bottom = self.min_y.unwrap_or(min_y);
        let visible_top = self.cut_y.unwrap_or(max_y);
        let eye_y = max_y.max(visible_top) + 25.0;
        let near = (eye_y - visible_top - 0.05).max(0.01);
        let far = (eye_y - visible_bottom + 0.05).max(near + 1.0);
        (eye_y, near, far)
    }
}

/// One tile a batch writes: where it goes, and the square it covers.
#[derive(Clone, Debug)]
pub struct CaptureJob {
    pub out: PathBuf,
    pub frame: OrthoCapture,
    /// `render_chunk.py --transparent` (`film_transparent`), which `render_floor_chunk.py` passes
    /// for every layer above the ground floor: the tile is RGBA and the backdrop is absent rather
    /// than dark, so Periscope can alpha-composite the floor over the ones below it.
    pub transparent: bool,
    /// The chunk's per-pixel cut field, as `render_cut_field.py` reads it (see [`CutField`]).
    pub field: Option<PathBuf>,
    /// Where to write the tile's heights PNG (see [`heights_png`]), if wanted.
    pub heights: Option<PathBuf>,
}

/// `EFT_ORTHO_BATCH=<file.json>`: every chunk of every layer, rendered from ONE pack load.
#[derive(Debug)]
pub struct CaptureBatch {
    pub jobs: Vec<CaptureJob>,
    /// Square output size in pixels, shared by every job -- one render target serves them all.
    pub pixels: u32,
    /// The largest job field, in floats, so one GPU buffer holds any of them.
    pub field_floats: usize,
    /// `render.puddleOpacity` / `render.waterOpacity`: puddle coverage and untextured water
    /// opacity, so shallow water shows the floor under it.
    pub puddle_opacity: f32,
    pub water_opacity: f32,
    /// Load only the instances under the jobs' squares, as a single tile does, instead of the
    /// whole map. For a few tiles of one place, such as a preview of every layer of a square.
    pub region: bool,
}

/// Parsed once: the batch file is read from disk, and these accessors are called from several
/// systems (and from the CPU blob build) every time they need to know whether a capture is on.
fn batch() -> Option<&'static CaptureBatch> {
    static FIRST: OnceLock<Option<CaptureBatch>> = OnceLock::new();
    let first = FIRST.get_or_init(|| parse_batch(std::env::var("EFT_ORTHO_BATCH").ok()?));
    match *SERVED.read().unwrap() {
        Some(b) => Some(b),
        None => first.as_ref(),
    }
}

/// PERF_SERVE: the batch handed over after the first one.
static SERVED: std::sync::RwLock<Option<&'static CaptureBatch>> = std::sync::RwLock::new(None);

/// PERF_SERVE: commands read from stdin, one a line: `batch FILE`, `exclude PREFIXES`, `pack DIR`,
/// `reload`, `quit`.
fn commands_in() -> &'static std::sync::Mutex<std::sync::mpsc::Receiver<String>> {
    static RX: OnceLock<std::sync::Mutex<std::sync::mpsc::Receiver<String>>> = OnceLock::new();
    RX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::stdin().lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    return;
                }
            }
            let _ = tx.send("quit".into());
        });
        std::sync::Mutex::new(rx)
    })
}

fn parse_batch(path: String) -> Option<CaptureBatch> {
    let txt = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            error!("EFT_ORTHO_BATCH='{path}': {e}");
            return None;
        }
    };
    let root: serde_json::Value = match serde_json::from_str(&txt) {
        Ok(v) => v,
        Err(e) => {
            error!("EFT_ORTHO_BATCH='{path}': not JSON: {e}");
            return None;
        }
    };
    let pixels = match root.get("pixels").and_then(|v| v.as_u64()) {
        Some(p) if p > 0 && p <= 16384 => p as u32,
        _ => {
            error!("EFT_ORTHO_BATCH='{path}': want \"pixels\": a square size in 1..=16384");
            return None;
        }
    };
    let opacity = |key: &str| -> Option<f32> {
        match root.get(key) {
            None => Some(1.0),
            Some(v) => v.as_f64().filter(|o| (0.0..=1.0).contains(o)).map(|o| o as f32),
        }
    };
    let (Some(puddle_opacity), Some(water_opacity)) = (opacity("puddleOpacity"), opacity("waterOpacity"))
    else {
        error!("EFT_ORTHO_BATCH='{path}': \"puddleOpacity\"/\"waterOpacity\" must be in 0..=1");
        return None;
    };
    let region = match root.get("region") {
        None => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(_) => {
            error!("EFT_ORTHO_BATCH='{path}': \"region\" must be true or false");
            return None;
        }
    };
    let Some(raw_jobs) = root.get("jobs").and_then(|v| v.as_array()) else {
        error!("EFT_ORTHO_BATCH='{path}': want \"jobs\": an array of tiles");
        return None;
    };
    let vec2 = |job: &serde_json::Value, key: &str| -> Option<Vec2> {
        let a = job.get(key)?.as_array()?;
        if a.len() != 2 {
            return None;
        }
        Some(Vec2::new(a[0].as_f64()? as f32, a[1].as_f64()? as f32))
    };
    let mut jobs = Vec::with_capacity(raw_jobs.len());
    let mut field_floats = 0;
    for (i, job) in raw_jobs.iter().enumerate() {
        let bad = |what: &str| -> Option<CaptureBatch> {
            error!("EFT_ORTHO_BATCH='{path}' job {i}: {what}");
            None
        };
        let Some(out) = job.get("out").and_then(|v| v.as_str()) else {
            return bad("want \"out\": the PNG path to write");
        };
        let Some(center) = vec2(job, "center") else {
            return bad("want \"center\": [x, z] in GAME space");
        };
        let Some(span) = job.get("span").and_then(|v| v.as_f64()) else {
            return bad("want \"span\": the square side in metres");
        };
        // right/down default to the identity raster frame (+X right, +Z down), as EFT_ORTHO's
        // 3-number form does. A frame that names one must name both.
        let (right, down) = match (job.get("right"), job.get("down")) {
            (None, None) => (Vec2::X, Vec2::Y),
            (Some(_), Some(_)) => match (vec2(job, "right"), vec2(job, "down")) {
                (Some(r), Some(d)) => (r, d),
                _ => return bad("\"right\"/\"down\" must each be [x, z]"),
            },
            _ => return bad("\"right\" and \"down\" go together; give both or neither"),
        };
        let height = |key: &str| -> Result<Option<f32>, ()> {
            match job.get(key) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => v.as_f64().map(|h| Some(h as f32)).ok_or(()),
            }
        };
        let (Ok(min_y), Ok(cut_y)) = (height("minY"), height("cutY")) else {
            return bad("\"minY\"/\"cutY\" must each be one number of metres (world Y)");
        };
        let transparent = match job.get("transparent") {
            None => false,
            Some(serde_json::Value::Bool(b)) => *b,
            Some(_) => return bad("\"transparent\" must be true or false"),
        };
        let field = match job.get("field") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(f)) => {
                let f = PathBuf::from(f);
                match field_size(&f) {
                    Ok((w, h)) => field_floats = field_floats.max(3 * w * h),
                    Err(e) => return bad(&format!("field '{}': {e}", f.display())),
                }
                Some(f)
            }
            Some(_) => return bad("\"field\" must be a path"),
        };
        let heights = match job.get("heights") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(_)) if perf().no_heights => None,
            Some(serde_json::Value::String(f)) => Some(PathBuf::from(f)),
            Some(_) => return bad("\"heights\" must be a path"),
        };
        if field.is_some() && (min_y.is_some() || cut_y.is_some()) {
            return bad("a job with a \"field\" takes its heights from it; drop \"minY\"/\"cutY\"");
        }
        match OrthoCapture::new(center, span as f32, right, down, min_y, cut_y) {
            Ok(frame) => {
                jobs.push(CaptureJob { out: PathBuf::from(out), frame, transparent, field, heights })
            }
            Err(e) => return bad(&e),
        }
    }
    if jobs.is_empty() {
        error!("EFT_ORTHO_BATCH='{path}': no jobs");
        return None;
    }
    info!("ortho batch: {} tile(s) at {pixels}px from '{path}'", jobs.len());
    Some(CaptureBatch { jobs, pixels, field_floats, puddle_opacity, water_opacity, region })
}

/// Floats before the texels in the cut-field GPU buffer: `[enabled, width, height, span,
/// centre.xz, right.xz, down.xz]` in GAME XZ, padded to 16.
pub const CUT_FIELD_HEADER: usize = 16;
const FIELD_MAGIC: &[u8; 4] = b"PCF1";

/// A cut-field file: `PCF1`, then `width` and `height` as little-endian u32, then three
/// `height x width` little-endian f32 planes -- cut, floor, coverage. Rows run along the frame's
/// `down`, columns along its `right`, and texel centres sit at `(i + 0.5) / n` of the render
/// square: the arrays `render_cut_chunks.py::chunk_fields` hands Blender for one layer.
fn field_size(path: &Path) -> Result<(usize, usize), String> {
    let mut head = [0u8; 12];
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    std::io::Read::read_exact(&mut f, &mut head).map_err(|e| e.to_string())?;
    if &head[..4] != FIELD_MAGIC {
        return Err("not a PCF1 cut-field file".into());
    }
    let w = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
    let want = 12 + 12 * w as u64 * h as u64;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    if w < 2 || h < 2 || len != want {
        return Err(format!("{w}x{h} needs {want} bytes, file has {len}"));
    }
    Ok((w, h))
}

/// The GPU buffer's contents for one job: the header, then the field's planes. The opacities
/// are stored as `1 - opacity`, so the zeroed buffer of an ordinary launch changes nothing.
/// Slot 12 is the tile kind for the cutout test: 1 opaque, 2 transparent.
fn field_buffer(b: &CaptureBatch, job: &CaptureJob) -> Result<Vec<f32>, String> {
    let frame = &job.frame;
    let mut data = vec![0.0f32; CUT_FIELD_HEADER];
    data[10] = 1.0 - b.puddle_opacity;
    data[11] = 1.0 - b.water_opacity;
    data[12] = if job.transparent { 2.0 } else { 1.0 };
    let Some(path) = job.field.as_deref() else { return Ok(data) };
    let (w, h) = field_size(path)?;
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    data[..10].copy_from_slice(&[
        1.0, w as f32, h as f32, frame.span,
        frame.center.x, frame.center.y, frame.right.x, frame.right.y, frame.down.x, frame.down.y,
    ]);
    data.extend(bytes[12..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())));
    Ok(data)
}

/// The current job's cut field, crossing to the render world (`gpu_driven::prepare_cut_field`).
/// Fragments above its cut, below its floor or under one half coverage are discarded, as the
/// node group `render_cut_field.py` adds to every material does.
#[derive(Resource, Clone)]
pub struct CutField {
    pub data: Arc<Vec<f32>>,
    pub gen: u64,
}

impl Default for CutField {
    fn default() -> Self {
        Self { data: Arc::new(vec![0.0; CUT_FIELD_HEADER]), gen: 0 }
    }
}

impl ExtractResource for CutField {
    type Source = CutField;
    fn extract_resource(s: &Self) -> Self {
        s.clone()
    }
}

/// True in an `EFT_ORTHO_BATCH` process: tiles only, nothing interactive.
pub fn batch_active() -> bool {
    batch().is_some()
}

/// Untextured water's opacity when a batch draws it translucent, so it must join the blend pass.
pub fn capture_water_opacity() -> Option<f32> {
    batch().map(|b| b.water_opacity).filter(|o| *o < 1.0)
}

/// Floats the cut-field GPU buffer must hold: the header plus the batch's largest field.
pub fn cut_field_floats() -> usize {
    CUT_FIELD_HEADER + if perf().serve { 3 << 20 } else { batch().map_or(0, |b| b.field_floats) }
}

/// The frame the camera is BUILT with: the single `EFT_ORTHO` square, or a batch's first tile.
///
/// `EFT_ORTHO="cx,cz,span"` or `"cx,cz,span,right_x,right_z,down_x,down_z"` -- centre in GAME XZ,
/// square side in metres, and the raster's right/down game-XZ unit vectors (default right=+X,
/// down=+Z); the same numbers `render_chunk.py` takes. `EFT_ORTHO_MIN_Y` and `EFT_ORTHO_CUT_Y`
/// are its `--minimum-height` / `--cut-height`, each independently optional.
pub fn ortho_capture() -> Option<OrthoCapture> {
    if let Some(b) = batch() {
        return Some(b.jobs[0].frame);
    }
    let raw = std::env::var("EFT_ORTHO").ok()?;
    let v: Vec<f32> = raw.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let (center, span, right, down) = match v.len() {
        3 => (Vec2::new(v[0], v[1]), v[2], Vec2::X, Vec2::Y),
        7 => (
            Vec2::new(v[0], v[1]),
            v[2],
            Vec2::new(v[3], v[4]),
            Vec2::new(v[5], v[6]),
        ),
        _ => {
            error!("EFT_ORTHO='{raw}': want 3 or 7 comma-separated numbers (cx,cz,span[,rx,rz,dx,dz])");
            return None;
        }
    };
    let height = |key: &str| -> Result<Option<f32>, ()> {
        match std::env::var(key) {
            Err(_) => Ok(None),
            Ok(v) => match v.trim().parse::<f32>() {
                Ok(h) if h.is_finite() => Ok(Some(h)),
                _ => {
                    error!("{key}='{v}': want one finite number (metres of world Y)");
                    Err(())
                }
            },
        }
    };
    let (Ok(min_y), Ok(cut_y)) = (height("EFT_ORTHO_MIN_Y"), height("EFT_ORTHO_CUT_Y")) else {
        return None;
    };
    match OrthoCapture::new(center, span, right, down, min_y, cut_y) {
        Ok(c) => Some(c),
        Err(e) => {
            error!("EFT_ORTHO='{raw}': {e}");
            None
        }
    }
}

/// Which instance selection the CPU blob build should apply for this process.
///
/// `capture_select` mirrors the Blender importer's `select_bounded`, whose three steps are the
/// chunk-box AABB test, an albedo-prefix exclusion and a dedupe of identical placements. Only the
/// box test depends on the chunk -- and it is PIXEL-REDUNDANT: its XZ extent is the ortho frustum's
/// own square and its Y range strictly contains the camera's clip range (box relaxes the cut by
/// 0.1 m, the camera by 0.05), so anything it drops the frustum and near/far planes drop too. A
/// batch therefore builds ONE whole-map blob and lets the per-tile camera do the cutting, which is
/// the whole reason a tile costs a frame instead of a pack load.
pub enum CaptureSelection {
    /// Not capturing: the realtime path, untouched.
    Off,
    /// One tile. Keep the box test as well -- on a single square it is a large, free saving in
    /// blob size and build time, and it is the form verified instance-for-instance against the
    /// Blender importer.
    Chunk(OrthoCapture),
    /// A batch: every tile draws from one resident blob, so only the chunk-independent steps run.
    /// The squares only choose which textures load.
    WholeMap(Vec<OrthoCapture>),
    /// A batch with `"region": true`: the box test against the union of its jobs' squares.
    Region(Vec<OrthoCapture>),
}

pub fn capture_selection() -> CaptureSelection {
    if let Some(b) = batch() {
        if perf().serve_whole {
            let all = OrthoCapture::new(Vec2::ZERO, 1.0e5, Vec2::NEG_X, Vec2::Y, None, None).unwrap();
            return CaptureSelection::WholeMap(vec![all]);
        }
        let frames = b.jobs.iter().map(|j| j.frame).collect();
        if b.region {
            return CaptureSelection::Region(frames);
        }
        return CaptureSelection::WholeMap(frames);
    }
    match ortho_capture() {
        Some(c) => CaptureSelection::Chunk(c),
        None => CaptureSelection::Off,
    }
}

/// The capture's square output size in PHYSICAL pixels: the plan's `renderPixels` and
/// `render_chunk.py --resolution`. A batch carries it in the file; a single tile takes
/// `EFT_ORTHO_PIXELS`.
///
/// Present => the camera renders to an OFFSCREEN image of exactly this size, so the output is
/// independent of the window, the desktop's display scaling and any UI. Absent on a single tile =>
/// the window is the target, as before, which keeps an interactive `EFT_ORTHO` launch usable for
/// eyeballing a frame.
pub fn ortho_capture_pixels() -> Option<u32> {
    if let Some(b) = batch() {
        return Some(b.pixels);
    }

    let raw = std::env::var("EFT_ORTHO_PIXELS").ok()?;
    match raw.trim().parse::<u32>() {
        Ok(px) if px > 0 && px <= 16384 => Some(px),
        _ => {
            eprintln!("EFT_ORTHO_PIXELS='{raw}': want a square size in 1..=16384");
            None
        }
    }
}

/// True for any capture process, cached: the render world asks once per frame.
///
/// A tile must be REPRODUCIBLE -- the same square rendered twice, in two processes or twice in one
/// batch, has to come out the same -- so a capture freezes the animation clock (`gfx.w`, the phase
/// behind the grass sway and the water shimmer). Left running, a batch renders each tile at a
/// different instant and no two runs agree; measured on Factory chunk 1,1, six identical jobs in
/// one batch drifted apart by up to 17k pixels. Blender renders a still scene, so frozen is also
/// the contract.
pub fn capturing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ortho_capture().is_some())
}

/// Profiling probes, read once from `PERF_*` variables.
pub struct Perf {
    /// Tiles in flight: a new tile every frame, results collected as they arrive.
    pub pipe: usize,
    pub no_png: bool,
    pub png_mem: bool,
    pub no_readback: bool,
    pub no_heights: bool,
    pub split: bool,
    pub h16: bool,
    pub rbpool: bool,
    pub serve: bool,
    /// Load the whole map and every texture, whatever the first batch covers.
    pub serve_whole: bool,
    /// Keep rendering while waiting for a batch instead of blocking.
    pub serve_spin: bool,
}

pub fn perf() -> &'static Perf {
    static P: OnceLock<Perf> = OnceLock::new();
    P.get_or_init(|| {
        let on = |k: &str| std::env::var_os(k).is_some();
        Perf {
            pipe: std::env::var("PERF_PIPE").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            no_png: on("PERF_NO_PNG"),
            png_mem: on("PERF_PNG_MEM"),
            no_readback: on("PERF_NO_READBACK"),
            no_heights: on("PERF_NO_HEIGHTS") || on("PERF_NO_READBACK"),
            h16: on("PERF_H16"),
            rbpool: on("PERF_RBPOOL"),
            serve: on("PERF_SERVE"),
            serve_whole: on("PERF_SERVE_WHOLE"),
            serve_spin: on("PERF_SERVE_SPIN"),
            split: on("PERF_SPLIT") || on("PERF_NO_PNG") || on("PERF_PNG_MEM"),
        }
    })
}

/// Microseconds: colour convert, colour encode, colour write, heights convert, heights encode,
/// heights write.
pub static PERF_US: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn timed<T>(i: usize, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let r = f();
    PERF_US[i].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    r
}

fn perf_save(img: image::DynamicImage, out: &Path, base: usize) {
    if perf().no_png {
        return;
    }
    let mut bytes = std::io::Cursor::new(Vec::new());
    timed(base + 1, || img.write_to(&mut bytes, image::ImageFormat::Png)).expect("png");
    if !perf().png_mem {
        timed(base + 2, || {
            std::fs::create_dir_all(out.parent().unwrap()).unwrap();
            std::fs::write(out, bytes.into_inner()).unwrap()
        });
    }
}

/// True when some batch job asks for heights, so the depth readback must be installed.
pub fn capture_heights() -> bool {
    perf().serve || batch().is_some_and(|b| b.jobs.iter().any(|j| j.heights.is_some()))
}

/// World Y of a heights PNG value `v`: `v / 100 - HEIGHTS_OFFSET_M` metres; 0 is nothing drawn.
pub const HEIGHTS_OFFSET_M: f32 = 200.0;

/// Reverse-z depth to a 16-bit heights image: centimetres above `-HEIGHTS_OFFSET_M`, clamped to
/// 1..=65535, and 0 where depth is still the clear value. Orthographic depth is linear in distance:
/// 1 at `near`, 0 at `far`.
fn heights_png(d: &crate::ortho_heights::Depth, eye_y: f32, near: f32, far: f32) -> Vec<u16> {
    d.data
        .iter()
        .map(|&z| {
            if z <= 0.0 {
                return 0;
            }
            let y = eye_y - (far - z * (far - near));
            ((y + HEIGHTS_OFFSET_M) * 100.0).round().clamp(1.0, 65535.0) as u16
        })
        .collect()
}

/// True when the batch holds at least one `--transparent` tile, so the display chain must carry
/// scene alpha all the way out (see `render::grade::pass_alpha_lane`). Decided once for the
/// process: the grade pass's alpha lane is a pipeline-wide constant, not a per-tile one, and an
/// opaque tile is unaffected by it because its own clear colour is opaque.
pub fn capture_transparent() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| perf().serve || batch().is_some_and(|b| b.jobs.iter().any(|j| j.transparent)))
}

/// `EFT_ORTHO_OFFSCREEN=0` sends a single tile back to the window instead of an image. Kept as the
/// A/B for the one class of error an offscreen target exists to remove: the window's size is in
/// LOGICAL pixels, so a scaled desktop silently rescales the tile, and its swapchain carries
/// whatever was drawn over it. A batch ignores this -- it has no usable window at all.
pub fn offscreen() -> bool {
    batch().is_some()
        || std::env::var("EFT_ORTHO_OFFSCREEN").map(|v| v.trim() != "0").unwrap_or(true)
}

/// The offscreen image every capture frame is drawn into, and read back from.
#[derive(Resource)]
pub struct CaptureTarget {
    pub image: Handle<Image>,
}

impl CaptureTarget {
    /// Create the target and the camera component that draws into it.
    ///
    /// `Rgba8UnormSrgb`, matching the swapchain's encoding so an offscreen tile and a
    /// window-captured one hold the same values; the screenshot path substitutes its own COPY_SRC
    /// texture as the colour attachment, so the image's own usages need nothing added.
    pub fn new(images: &mut Assets<Image>, pixels: u32) -> (Self, Camera) {
        let mut image = Image::new_target_texture(pixels, pixels, TextureFormat::Rgba8UnormSrgb);
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let image = images.add(image);
        let camera = Camera {
            target: RenderTarget::Image(image.clone().into()),
            ..default()
        };
        (Self { image }, camera)
    }
}

/// Where the batch driver is in the one job it is working on.
#[derive(Default, PartialEq, Eq, Clone, Copy, Debug)]
enum Phase {
    /// Waiting for the pack, the GPU build and the draw pipelines, then settling.
    #[default]
    Loading,
    /// The camera is on this job's square; let the frames that need it go through.
    Arming(u32),
    /// Readback requested; waiting for the pixels.
    Reading,
    /// Every tile written; waiting on the PNG encoders.
    Draining,
    /// PERF_SERVE: every file written; waiting for a command.
    Serving,
}

#[derive(Resource, Default)]
struct BatchState {
    job: usize,
    phase: Phase,
    settle: i32,
    /// Set by the screenshot observer when job `job`'s pixels have arrived.
    captured: bool,
    /// Job `job`'s heights readback is still outstanding.
    heights_pending: bool,
    /// PNG encodes, running on the IO pool so they overlap the next tile's render instead of
    /// stalling it. Joined in `Draining`.
    saves: Vec<Task<()>>,
    start: Option<Instant>,
    job_start: Option<Instant>,
    /// Per-tile wall time, for the summary line.
    times_ms: Vec<f32>,
    frames: u32,
    /// Tiles whose pixels / heights have arrived (pipelined probe).
    arrived: usize,
    heights_arrived: usize,
    rendered: Option<Instant>,
    /// Heights requests made by earlier batches.
    gen_base: u64,
    /// Wait for this map epoch before the next tile.
    want_epoch: u64,
    pixels: u32,
    idle: u32,
    handed: Option<Instant>,
}

/// How many frames to hold a new camera before reading it back. One does: the camera is
/// extracted and drawn in the frame it is set, and with `EFT_HIZ=0` nothing in the capture path
/// is temporal (one matches four in pixels). `EFT_ORTHO_BATCH_ARM=<n>` tunes it.
fn arm_frames() -> u32 {
    std::env::var("EFT_ORTHO_BATCH_ARM")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(1)
}

/// Frames to wait once everything has loaded, before the first tile. The load gate already
/// covers what a tile draws, so one matches forty in pixels. `EFT_ORTHO_BATCH_SETTLE=<n>` tunes
/// it; `EFT_SHOT_SETTLE` is the interactive screenshot's and does not apply here.
fn batch_settle_frames() -> i32 {
    std::env::var("EFT_ORTHO_BATCH_SETTLE")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(1)
}

/// Render every job in the batch from the one pack load: point the camera at a square, let it
/// settle, read the offscreen target back, write the PNG off-thread, move to the next.
#[allow(clippy::too_many_arguments)]
fn drive_batch(
    mut commands: Commands,
    mut st: ResMut<BatchState>,
    mut target: Option<ResMut<CaptureTarget>>,
    pending: Res<crate::PendingMapLoad>,
    gpu_load: Option<Res<crate::render::GpuLoadSignal>>,
    pack: Option<Res<crate::render::LoadedPack>>,
    render_path: Res<crate::render::RenderPath>,
    mut cam: Query<(&mut Transform, &mut Projection, &mut Camera), With<crate::render::CullCamera>>,
    (mut images, mut epoch, mut switch): (ResMut<Assets<Image>>, ResMut<crate::render::MapEpoch>, ResMut<crate::MapSwitch>),
    mut clear: ResMut<ClearColor>,
    mut field: ResMut<CutField>,
    mut heights: Option<ResMut<crate::ortho_heights::HeightsRequest>>,
    mut exit: MessageWriter<bevy::app::AppExit>,
) {
    let Some(b) = batch() else { return };
    let Some(target) = target.as_mut() else { return };
    let Some(pack) = pack else { return };

    if st.start.is_some() && st.rendered.is_none() {
        st.frames += 1;
    }
    if st.phase == Phase::Arming(0) && (perf().pipe > 0 || perf().no_readback) {
        let n = b.jobs.len();
        // `job` counts issued tiles here.
        for i in 0..st.job {
            if b.jobs[i].heights.is_some() {
                if let Some(r) = crate::ortho_heights::take(st.gen_base + i as u64 + 1) {
                    let depth = r.expect("heights");
                    let bounds = pack.0.manifest.bounds;
                    let (eye_y, near, far) = b.jobs[i].frame.clip(bounds[1], bounds[4]);
                    let out = b.jobs[i].heights.clone().unwrap();
                    st.heights_arrived += 1;
                    st.saves.push(IoTaskPool::get().spawn(async move {
                        save_heights(&out, &depth, eye_y, near, far);
                    }));
                }
            }
        }
        let want_heights = b.jobs.iter().filter(|j| j.heights.is_some()).count();
        if st.job < n {
            let done = if perf().no_readback { st.job } else if want_heights > 0 { st.arrived.min(st.heights_arrived) } else { st.arrived };
            if st.job - done >= perf().pipe.max(1) {
                return;
            }
            let job = &b.jobs[st.job];
            let Ok((mut tf, mut proj, _)) = cam.single_mut() else { return };
            *field = CutField { data: Arc::new(field_buffer(b, job).expect("field")), gen: field.gen + 1 };
            let bounds = pack.0.manifest.bounds;
            let (otf, oproj) = job.frame.camera(bounds[1], bounds[4]);
            *tf = otf;
            *proj = oproj;
            clear.0 = if job.transparent { Color::NONE } else { opaque_background() };
            if !perf().no_readback {
                if job.heights.is_some() {
                    let (eye_y, near, far) = job.frame.clip(bounds[1], bounds[4]);
                    let h = heights.as_mut().unwrap();
                    h.gen = st.gen_base + st.job as u64 + 1;
                    h.clip = [eye_y, near, far, 0.0];
                }
                commands
                    .spawn(bevy::render::view::screenshot::Screenshot::image(target.image.clone()))
                    .observe(save_tile(job.out.clone(), job.transparent));
            }
            st.job += 1;
            return;
        }
        if perf().no_readback {
            st.arrived += 1;
            if st.arrived < 4 {
                return;
            }
        } else if st.arrived < n || st.heights_arrived < want_heights {
            return;
        }
        let ms = st.start.unwrap().elapsed().as_secs_f32() * 1000.0;
        st.times_ms = vec![ms / n as f32; n];
        st.phase = Phase::Draining;
        return;
    }
    match st.phase {
        Phase::Loading => {
            // The same gate `auto_screenshot` uses, and for the same reason: a draw specialization
            // still compiling draws NOTHING, with no error and no missing resource, so an early
            // capture yields a sky-only image that looks like a real render.
            let pipelines_ok = *render_path != crate::render::RenderPath::GpuDriven
                || crate::render::gpu_driven::DRAW_PIPELINES_READY
                    .load(std::sync::atomic::Ordering::Relaxed);
            let built = crate::render::gpu_driven::BUILT_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
            let mut ready = built >= st.want_epoch
                && pending.loading().is_none()
                && gpu_load.as_ref().map(|s| !s.in_progress()).unwrap_or(true)
                && pipelines_ok;
            if ready {
                match relief::ready() {
                    Ok(r) => ready = r,
                    Err(e) => {
                        error!("ortho batch: {e}");
                        exit.write(bevy::app::AppExit::error());
                        return;
                    }
                }
            }
            if !ready {
                st.settle = 0;
                return;
            }
            st.settle += 1;
            // A new render target needs a frame to reach the render world.
            if st.settle < batch_settle_frames().max(if st.handed.is_some() { 2 } else { 0 }) {
                return;
            }
            st.start = Some(Instant::now());
            st.phase = Phase::Arming(0);
        }
        Phase::Arming(n) => {
            if n == 0 {
                let Ok((mut tf, mut proj, _)) = cam.single_mut() else { return };
                let frame = b.jobs[st.job].frame;
                // A tile that silently lost its field would render uncut and look plausible.
                match field_buffer(b, &b.jobs[st.job]) {
                    Ok(data) => *field = CutField { data: Arc::new(data), gen: field.gen + 1 },
                    Err(e) => {
                        error!("ortho batch: job {} field: {e}", st.job);
                        exit.write(bevy::app::AppExit::error());
                        return;
                    }
                }
                let bounds = pack.0.manifest.bounds;
                let (otf, oproj) = frame.camera(bounds[1], bounds[4]);
                *tf = otf;
                *proj = oproj;
                // Transparent layers clear to nothing at all; opaque ones to the Blender world
                // colour `setup` chose from the light rig.
                clear.0 = if b.jobs[st.job].transparent {
                    Color::NONE
                } else {
                    opaque_background()
                };
                st.job_start = Some(Instant::now());
            }
            if n + 1 < arm_frames() {
                st.phase = Phase::Arming(n + 1);
                return;
            }
            st.captured = false;
            let job = &b.jobs[st.job];
            st.heights_pending = job.heights.is_some();
            if st.heights_pending {
                let Some(req) = heights.as_mut() else { return };
                req.gen = st.gen_base + st.job as u64 + 1;
            }
            commands
                .spawn(bevy::render::view::screenshot::Screenshot::image(target.image.clone()))
                .observe(save_tile(job.out.clone(), job.transparent));
            st.phase = Phase::Reading;
        }
        Phase::Reading => {
            if st.heights_pending {
                let job = &b.jobs[st.job];
                match crate::ortho_heights::take(st.gen_base + st.job as u64 + 1) {
                    None => {}
                    Some(Err(e)) => {
                        error!("ortho batch: job {} heights: {e}", st.job);
                        exit.write(bevy::app::AppExit::error());
                        return;
                    }
                    Some(Ok(depth)) => {
                        let bounds = pack.0.manifest.bounds;
                        let (eye_y, near, far) = job.frame.clip(bounds[1], bounds[4]);
                        let out = job.heights.clone().unwrap();
                        st.saves.push(IoTaskPool::get().spawn(async move {
                            save_heights(&out, &depth, eye_y, near, far);
                        }));
                        st.heights_pending = false;
                    }
                }
            }
            if !st.captured || st.heights_pending {
                return;
            }
            let ms = st.job_start.map(|t| t.elapsed().as_secs_f32() * 1000.0).unwrap_or(0.0);
            st.times_ms.push(ms);
            info!(
                "ortho batch: tile {}/{} -> {} ({ms:.0} ms)",
                st.job + 1,
                b.jobs.len(),
                b.jobs[st.job].out.display()
            );
            st.job += 1;
            st.phase = if st.job < b.jobs.len() { Phase::Arming(0) } else { Phase::Draining };
        }
        Phase::Draining => {
            if st.rendered.is_none() {
                st.rendered = Some(Instant::now());
                let s = st.rendered.unwrap() - st.start.unwrap();
                info!("PERF frames={} render_s={:.3} pending_saves={}", st.frames, s.as_secs_f32(), st.saves.len());
            }
            st.saves.retain_mut(|t| block_on(future::poll_once(t)).is_none());
            if !st.saves.is_empty() {
                return;
            }
            let total = st.start.map(|t| t.elapsed().as_secs_f32()).unwrap_or(0.0);
            let n = st.times_ms.len().max(1);
            let us: Vec<f32> = PERF_US
                .iter()
                .map(|v| v.load(std::sync::atomic::Ordering::Relaxed) as f32 / 1000.0 / n as f32)
                .collect();
            info!(
                "PERF drain_s={:.3} per-tile ms: colour convert/encode/write {:.2}/{:.2}/{:.2}, heights {:.2}/{:.2}/{:.2}",
                st.rendered.unwrap().elapsed().as_secs_f32(), us[0], us[1], us[2], us[3], us[4], us[5]
            );
            let mean = st.times_ms.iter().sum::<f32>() / n as f32;
            info!(
                "ortho batch: {} tile(s) in {total:.2} s ({mean:.0} ms/tile rendered, \
                 {:.0} ms/tile including the one-time load)",
                st.times_ms.len(),
                total * 1000.0 / n as f32
            );
            if perf().serve {
                println!("SERVED jobs={} render_s={:.3} total_s={total:.3} handed_s={:.3}", st.times_ms.len(),
                    (st.rendered.unwrap() - st.start.unwrap()).as_secs_f32(),
                    st.handed.map_or(0.0, |t| t.elapsed().as_secs_f32()));
                PERF_US.iter().for_each(|v| v.store(0, std::sync::atomic::Ordering::Relaxed));
                let gen_base = st.gen_base + b.jobs.len() as u64;
                *st = BatchState { phase: Phase::Serving, gen_base, want_epoch: st.want_epoch, pixels: b.pixels, ..default() };
                return;
            }
            exit.write(bevy::app::AppExit::Success);
        }
        Phase::Serving => {
            st.idle += 1;
            // A few frames first, so finished GPU work is released.
            let rx = commands_in().lock().unwrap();
            let line = if perf().serve_spin || st.idle < 8 {
                match rx.try_recv() {
                    Ok(l) => l,
                    Err(_) => return,
                }
            } else {
                rx.recv().unwrap_or_else(|_| "quit".into())
            };
            let (what, arg) = line.trim().split_once(' ').unwrap_or((line.trim(), ""));
            st.idle = 0;
            st.handed.get_or_insert_with(Instant::now);
            match what {
                "batch" => {
                    let Some(new) = parse_batch(arg.to_string()) else {
                        println!("SERVED error");
                        st.handed = None;
                        return;
                    };
                    let new: &'static CaptureBatch = Box::leak(Box::new(new));
                    if new.pixels != st.pixels {
                        let (t, camera) = CaptureTarget::new(&mut images, new.pixels);
                        images.remove(&target.image);
                        **target = t;
                        cam.single_mut().unwrap().2.target = camera.target;
                    }
                    *SERVED.write().unwrap() = Some(new);
                    st.phase = Phase::Loading;
                }
                // The selection and the geometry again from the pack in memory.
                "exclude" | "reload" => {
                    if what == "exclude" {
                        std::env::set_var("EFT_ORTHO_EXCLUDE", arg);
                    }
                    gpu_load.as_ref().unwrap().begin();
                    epoch.0 += 1;
                    st.want_epoch = epoch.0;
                }
                "pack" => {
                    switch.0 = Some(arg.to_string());
                    st.want_epoch = epoch.0 + 1;
                }
                _ => {
                    exit.write(bevy::app::AppExit::Success);
                }
            }
        }
    }
}

/// Encode and write one tile on the IO pool, so the next tile's render does not wait on PNG
/// compression (the single largest per-tile cost once the pack is resident).
/// The clear colour an opaque tile uses: the Blender world the rig's ambient comes from, or
/// Atlas's own clear when the capture asked for the pack's look.
fn opaque_background() -> Color {
    match crate::render::gpu_driven::capture_background() {
        Some(bg) => Color::LinearRgba(bevy::color::LinearRgba::rgb(bg.x, bg.y, bg.z)),
        None => Color::srgb(0.55, 0.58, 0.58),
    }
}

fn save_tile(
    out: PathBuf,
    transparent: bool,
) -> impl FnMut(On<bevy::render::view::screenshot::ScreenshotCaptured>, ResMut<BatchState>) {
    move |captured, mut st| {
        let img = captured.image.clone();
        let out = out.clone();
        let task = IoTaskPool::get().spawn(async move {
            let dyn_img = match img.try_into_dynamic() {
                Ok(d) => d,
                Err(e) => {
                    error!("ortho batch: {} not readable as an image: {e}", out.display());
                    return;
                }
            };
            if perf().split {
                let img = timed(0, || if transparent {
                    image::DynamicImage::from(dyn_img.to_rgba8())
                } else {
                    image::DynamicImage::from(dyn_img.to_rgb8())
                });
                return perf_save(img, &out, 0);
            }
            if let Some(dir) = out.parent() {
                if let Err(e) = std::fs::create_dir_all(dir) {
                    error!("ortho batch: {}: {e}", dir.display());
                    return;
                }
            }
            // RGB or RGBA, matching `render_chunk.py`'s `color_mode`.
            let written = if transparent {
                dyn_img.to_rgba8().save(&out)
            } else {
                dyn_img.to_rgb8().save(&out)
            };
            if let Err(e) = written {
                error!("ortho batch: {}: {e}", out.display());
            }
        });
        st.saves.push(task);
        st.captured = true;
        st.arrived += 1;
    }
}

fn save_heights(out: &Path, d: &crate::ortho_heights::Depth, eye_y: f32, near: f32, far: f32) {
    let px = timed(3, || if d.cm.is_empty() { heights_png(d, eye_y, near, far) } else { d.cm.clone() });
    let Some(img) = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(d.width, d.height, px) else {
        error!("ortho batch: {}: depth is not {}x{}", out.display(), d.width, d.height);
        return;
    };
    if perf().split {
        return perf_save(image::DynamicImage::from(img), out, 3);
    }
    if let Some(dir) = out.parent() {
        if let Err(e) = std::fs::create_dir_all(dir) {
            error!("ortho batch: {}: {e}", dir.display());
            return;
        }
    }
    if let Err(e) = img.save(out) {
        error!("ortho batch: {}: {e}", out.display());
    }
}

/// Overlay lines (zone outlines, routes) draw outside the cut field and would land in every tile.
fn hide_gizmos(mut store: ResMut<GizmoConfigStore>) {
    for (_, config, _) in store.iter_mut() {
        config.enabled = false;
    }
}

pub struct OrthoBatchPlugin;

impl Plugin for OrthoBatchPlugin {
    fn build(&self, app: &mut App) {
        if capturing() {
            app.add_systems(First, hide_gizmos);
        }
        if batch().is_none() {
            return;
        }
        app.init_resource::<BatchState>()
            .init_resource::<CutField>()
            .add_plugins(ExtractResourcePlugin::<CutField>::default())
            .add_systems(Update, drive_batch);
        if capture_heights() {
            app.add_plugins(crate::ortho_heights::OrthoHeightsPlugin);
        }
        if relief::relief().is_some() {
            app.add_plugins(relief::OrthoReliefPlugin);
        }
    }
}
