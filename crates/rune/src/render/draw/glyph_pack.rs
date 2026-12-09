//! Phase 1 emitted-draw and upload telemetry for the compact gray-glyph (`128 B → 24 B`)
//! measurement gate.
//!
//! Measures at the output of `emit_span_draws` (draw-weighted, after batching and occlusion
//! culling) without altering any shader ABI, vertex layout, draw call count, or pixel output.
//! When disabled (default in ordinary builds), the hot draw/upload paths execute a single relaxed
//! atomic load and perform zero per-glyph work or heap allocations.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::text::ATLAS_SIZE;

use super::RunPipeline;
use crate::render::{Instance, Kind};

/// Size of one wide [`Instance`] record in bytes (`size_of::<Instance>() == 128`).
pub const WIDE_INSTANCE_BYTES: u64 = std::mem::size_of::<Instance>() as u64;
/// Hypothetical packed gray-glyph vertex record size:
/// `rect: [f32; 4]` @ 0 (16 B) + `uv_origin: [u16; 2]` @ 16 (4 B) + `style_index: u32` @ 20 (4 B).
pub const COMPACT_GLYPH_BYTES: u64 = 24;
/// Gross vertex-byte reduction per replaced gray-glyph instance (`128 - 24 = 104`).
pub const GLYPH_PACK_SAVED_BYTES_PER_GLYPH: u64 = WIDE_INSTANCE_BYTES - COMPACT_GLYPH_BYTES;
/// Size of one deduplicated uniform style-table entry (`fill`, `clip`, `fade`, `gamma_and_pad`).
pub const COMPACT_STYLE_ENTRY_BYTES: u64 = 64;
/// Maximum unique deduplicated style entries per compact draw (`64 × 64 B = 4 KiB` uniform block).
pub const COMPACT_MAX_STYLES: usize = 64;

const _: () = {
    assert!(WIDE_INSTANCE_BYTES == 128);
    assert!(COMPACT_GLYPH_BYTES == 24);
    assert!(GLYPH_PACK_SAVED_BYTES_PER_GLYPH == 104);
    assert!(COMPACT_STYLE_ENTRY_BYTES == 64);
    assert!(COMPACT_MAX_STYLES == 64);
    assert!(ATLAS_SIZE <= u16::MAX as u32);
};

const FLAG_SUBPIXEL_LCD: u8 = 1 << 0;
const FLAG_ROTATED_TRANSFORMED: u8 = 1 << 1;
const FLAG_COLOR_EMOJI: u8 = 1 << 2;
const FLAG_GRADIENT_CLIP_FADE: u8 = 1 << 3;
const FLAG_MIXED_NON_GLYPH: u8 = 1 << 4;
const FLAG_INVALID_GLYPH: u8 = 1 << 5;

/// Bit-exact deduplication key for a compact gray-glyph draw's uniform style entry
/// (`fill`, `clip`, `fade`, `gamma`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GlyphStyleKey {
    fill: [u32; 4],
    clip: [u32; 4],
    fade: [u32; 4],
    gamma: u32,
}

impl GlyphStyleKey {
    const ZERO: Self = Self {
        fill: [0; 4],
        clip: [0; 4],
        fade: [0; 4],
        gamma: 0,
    };

    #[inline]
    fn from_instance(inst: &Instance) -> Self {
        Self {
            fill: inst.fill.map(f32::to_bits),
            clip: inst.clip.map(f32::to_bits),
            fade: inst.fade,
            gamma: inst.params[3].to_bits(),
        }
    }
}

/// Per-instance classification used by the compact gray-glyph eligibility gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GlyphInstanceClass {
    /// Plain gray atlas mask eligible for `24 B` packing + 64 B style-table entry.
    EligibleGrayGlyph(GlyphStyleKey),
    /// Subpixel / dual-source LCD glyph (`radii[0] != 0` atlas mask or `OUTLINE_MODE_RGB` outline).
    SubpixelLcd,
    /// Rotated (`params[0] != 0`), scaled/filtered (`uv[2..4] != 0`), or non-RGB outline
    /// (`radii[3] != 0`) glyph.
    RotatedOrTransformed,
    /// Gray atlas glyph with soft clip-fade or rounded-clip radius (`fade != [0; 4]`).
    ClipFade,
    /// Other ineligible `Kind::Glyph` (negative-gamma atlas fill, non-finite inputs, non-integral
    /// or out-of-range UV origin, mismatched atlas page, or non-zero omitted fields).
    InvalidOrOtherGlyph,
    /// Non-`Kind::Glyph` instance.
    NonGlyph(Option<Kind>),
}

/// Classifies one [`Instance`] against the exact `24 B` gray-glyph eligibility predicate matching
/// `shader.wgsl`'s `gray_mask` branch and omitted-field defaults.
///
/// When `expected_page` is `Some(page)`, also verifies `params[2]` matches the bound glyph atlas
/// page (`0` for `BatchBind::Image(_)`, `page + 1` for `BatchBind::Glyph(page)`).
#[inline]
pub(super) fn classify_glyph_instance(
    inst: &Instance,
    expected_page: Option<u32>,
) -> GlyphInstanceClass {
    let kind = inst.kind();
    if kind != Some(Kind::Glyph) {
        return GlyphInstanceClass::NonGlyph(kind);
    }

    // 1. Subpixel / dual-source LCD glyphs (atlas `lcd_mask` or outline `OUTLINE_MODE_RGB`).
    if inst.is_lcd_glyph() {
        return GlyphInstanceClass::SubpixelLcd;
    }

    // 2. Rotated (`params[0] != 0`), scaled/filtered (`uv[2..4] != 0`), or non-RGB outline
    //    (`radii[3] != 0`) glyphs. Checked before `radii[0] != 0` because rotated/filtered atlas
    //    glyphs bypass `lcd_mask` in `shader.wgsl`.
    if (inst.params[0] != 0.0 && inst.params[0].is_finite())
        || (inst.uv[2] != 0.0 && inst.uv[2].is_finite())
        || (inst.uv[3] != 0.0 && inst.uv[3].is_finite())
        || (inst.radii[3] != 0.0 && inst.radii[3].is_finite())
    {
        return GlyphInstanceClass::RotatedOrTransformed;
    }

    // Sub-threshold non-zero `radii[0]` violates `shader.wgsl`'s `gray_mask` (`i.radii.x == 0.0`).
    if inst.radii[0] != 0.0 && inst.radii[0].is_finite() {
        return GlyphInstanceClass::SubpixelLcd;
    }

    // 3. Finite inputs, non-negative gamma (`params[3] >= 0.0`, excluding atlas-fill passes),
    //    plain omitted-field defaults (`radii == [0; 4]`, `border == [0; 4]`), integral in-range
    //    `u16` atlas texel origin (`0..ATLAS_SIZE`), and matching bound glyph atlas page.
    let finite_core = inst.rect.iter().all(|v| v.is_finite())
        && inst.fill.iter().all(|v| v.is_finite())
        && inst.clip.iter().all(|v| v.is_finite())
        && inst.params.iter().all(|v| v.is_finite())
        && inst.uv.iter().all(|v| v.is_finite())
        && inst.radii.iter().all(|v| v.is_finite())
        && inst.border.iter().all(|v| v.is_finite());
    if !finite_core {
        return GlyphInstanceClass::InvalidOrOtherGlyph;
    }

    if inst.radii != [0.0; 4] || inst.border != [0.0; 4] || inst.params[3] < 0.0 {
        return GlyphInstanceClass::InvalidOrOtherGlyph;
    }

    let max_uv = ATLAS_SIZE as f32;
    let valid_uv = inst.uv[0] >= 0.0
        && inst.uv[1] >= 0.0
        && inst.uv[0] < max_uv
        && inst.uv[1] < max_uv
        && inst.uv[0].fract() == 0.0
        && inst.uv[1].fract() == 0.0;
    if !valid_uv {
        return GlyphInstanceClass::InvalidOrOtherGlyph;
    }

    if inst.params[2] < 0.0 || inst.params[2].fract() != 0.0 || inst.params[2] >= u32::MAX as f32 {
        return GlyphInstanceClass::InvalidOrOtherGlyph;
    }
    if let Some(page) = expected_page
        && inst.params[2] as u32 != page
    {
        return GlyphInstanceClass::InvalidOrOtherGlyph;
    }

    // 4. Soft clip-fade or rounded-clip radii (`fade != [0; 4]`): requires `clip_alpha_stops`
    //    instead of plain rectangular clipping.
    if inst.fade != [0; 4] {
        return GlyphInstanceClass::ClipFade;
    }

    GlyphInstanceClass::EligibleGrayGlyph(GlyphStyleKey::from_instance(inst))
}

/// Count of non-eligible emitted glyph draws and affected `Kind::Glyph` instances attributed to
/// one disqualification reason.
///
/// A single mixed draw with multiple disqualifiers increments each matching bucket so secondary
/// causes remain visible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlyphPackReasonBucket {
    /// Non-eligible emitted draws hitting this reason.
    pub draws: u64,
    /// Total `Kind::Glyph` instances inside those non-eligible draws.
    pub glyphs: u64,
}

impl GlyphPackReasonBucket {
    pub const fn new() -> Self {
        Self {
            draws: 0,
            glyphs: 0,
        }
    }

    #[inline]
    fn record(&mut self, glyphs: u64) {
        self.draws += 1;
        self.glyphs += glyphs;
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        self.draws += other.draws;
        self.glyphs += other.glyphs;
    }
}

/// Breakdown of why emitted draws containing `Kind::Glyph` could not be replaced as a whole `24 B`
/// compact gray-glyph draw without splitting draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlyphPackRejectReasons {
    /// Subpixel / dual-source LCD glyphs (`radii[0] != 0` atlas mask or `OUTLINE_MODE_RGB`).
    pub subpixel_lcd: GlyphPackReasonBucket,
    /// Rotated (`params[0] != 0`), scaled/filtered (`uv[2..4] != 0`), or non-RGB outline glyphs.
    pub rotated_transformed: GlyphPackReasonBucket,
    /// `Kind::Image` instances (color emoji, gradient-shaded text glyphs, or inline images) mixed
    /// into a draw containing `Kind::Glyph`.
    pub color_emoji: GlyphPackReasonBucket,
    /// Soft clip-fade / rounded-clip glyphs (`fade != [0; 4]`), or `Kind::Gradient` /
    /// `Kind::Radial` instances mixed into a glyph draw.
    pub gradient_clip_fade: GlyphPackReasonBucket,
    /// Any non-`Kind::Glyph` primitive mixed into the same emitted draw.
    pub mixed_with_non_glyph: GlyphPackReasonBucket,
    /// Exceeded the per-draw deduplicated uniform style-table cap (`COMPACT_MAX_STYLES == 64`).
    pub style_table_overflow: GlyphPackReasonBucket,
    /// Emitted on an ineligible pass (isolated layer target, extra format, or non-plain VS).
    pub non_plain_pass: GlyphPackReasonBucket,
    /// Negative gamma (atlas-fill), non-finite inputs, invalid UV origin, mismatched atlas page,
    /// or non-zero omitted fields (`radii[1..3]`, `border`).
    pub invalid_or_other_glyph: GlyphPackReasonBucket,
}

impl GlyphPackRejectReasons {
    pub const fn new() -> Self {
        Self {
            subpixel_lcd: GlyphPackReasonBucket::new(),
            rotated_transformed: GlyphPackReasonBucket::new(),
            color_emoji: GlyphPackReasonBucket::new(),
            gradient_clip_fade: GlyphPackReasonBucket::new(),
            mixed_with_non_glyph: GlyphPackReasonBucket::new(),
            style_table_overflow: GlyphPackReasonBucket::new(),
            non_plain_pass: GlyphPackReasonBucket::new(),
            invalid_or_other_glyph: GlyphPackReasonBucket::new(),
        }
    }

    fn merge(&mut self, other: &Self) {
        self.subpixel_lcd.merge(other.subpixel_lcd);
        self.rotated_transformed.merge(other.rotated_transformed);
        self.color_emoji.merge(other.color_emoji);
        self.gradient_clip_fade.merge(other.gradient_clip_fade);
        self.mixed_with_non_glyph.merge(other.mixed_with_non_glyph);
        self.style_table_overflow.merge(other.style_table_overflow);
        self.non_plain_pass.merge(other.non_plain_pass);
        self.invalid_or_other_glyph
            .merge(other.invalid_or_other_glyph);
    }
}

/// Logical (pre-cull, pre-draw) instance counts, kept separate from draw-weighted emitted counts
/// because spans may be occlusion-culled or redrawn across multiple damaged rectangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LogicalGlyphStats {
    pub instances: u64,
    pub glyph_instances: u64,
    pub eligible_gray_glyph_instances: u64,
}

impl LogicalGlyphStats {
    pub const fn new() -> Self {
        Self {
            instances: 0,
            glyph_instances: 0,
            eligible_gray_glyph_instances: 0,
        }
    }

    fn merge(&mut self, other: Self) {
        self.instances += other.instances;
        self.glyph_instances += other.glyph_instances;
        self.eligible_gray_glyph_instances += other.eligible_gray_glyph_instances;
    }
}

/// Classifies a logical (pre-cull, pre-draw) slice of painter [`Instance`]s.
pub fn classify_logical_instances(instances: &[Instance]) -> LogicalGlyphStats {
    let mut out = LogicalGlyphStats {
        instances: instances.len() as u64,
        glyph_instances: 0,
        eligible_gray_glyph_instances: 0,
    };
    for inst in instances {
        match classify_glyph_instance(inst, None) {
            GlyphInstanceClass::EligibleGrayGlyph(_) => {
                out.glyph_instances += 1;
                out.eligible_gray_glyph_instances += 1;
            }
            GlyphInstanceClass::SubpixelLcd
            | GlyphInstanceClass::RotatedOrTransformed
            | GlyphInstanceClass::ClipFade
            | GlyphInstanceClass::InvalidOrOtherGlyph => {
                out.glyph_instances += 1;
            }
            GlyphInstanceClass::NonGlyph(_) => {}
        }
    }
    out
}

/// Emitted-draw and upload telemetry for the Phase 1 compact gray-glyph (`128 B → 24 B`)
/// measurement gate.
///
/// Emitted totals are measured at the output of `emit_span_draws` (draw-weighted, right before
/// `pass.draw`) so whole-draw eligibility accurately reflects what can be replaced without
/// splitting mixed spans into extra draw calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlyphPackStats {
    // -- Logical (pre-cull) painter input counts --
    /// Logical (pre-cull) counts recorded during `prepare` when telemetry is active.
    pub logical: LogicalGlyphStats,

    // -- Emitted (draw-weighted) totals --
    /// Total `pass.draw` calls emitted through `draw_instances`.
    pub emitted_draws: u64,
    /// Total emitted instances across all draws (draw-weighted).
    pub emitted_instances: u64,
    /// Total emitted `Kind::Glyph` instances across all draws (draw-weighted).
    pub emitted_glyph_instances: u64,
    /// Emitted `Kind::Glyph` instances that individually satisfy the `24 B` gray-mask predicate
    /// (including glyphs trapped inside mixed/ineligible draws).
    pub eligible_gray_glyph_instances: u64,

    // -- Whole-draw eligibility (zero extra draws) --
    /// Emitted draws where the entire draw is replaceable by one `24 B` compact gray-glyph draw.
    pub eligible_whole_draw_runs: u64,
    /// Total glyph instances inside `eligible_whole_draw_runs`.
    pub eligible_whole_draw_glyphs: u64,
    /// Subset of `eligible_whole_draw_runs` that executed on `RunPipeline::PinnedGlyph`.
    pub eligible_pinned_glyph_runs: u64,
    /// Subset of `eligible_whole_draw_glyphs` that executed on `RunPipeline::PinnedGlyph`.
    pub eligible_pinned_glyphs: u64,
    /// Total deduplicated `64 B` style-table entries required across `eligible_whole_draw_runs`.
    pub compact_style_entries: u64,
    /// Run-length histogram of `eligible_whole_draw_runs`:
    /// `[1, 2..=4, 5..=8, 9..=16, 17..=32, 33..=64, 65..=256, 257+]`.
    pub eligible_run_len_histogram: [u64; 8],

    // -- Non-eligible glyph draws (draws containing >= 1 `Kind::Glyph` that cannot pack) --
    /// Emitted draws containing at least one `Kind::Glyph` that are not whole-draw eligible.
    pub non_eligible_glyph_draws: u64,
    /// Total `Kind::Glyph` instances inside `non_eligible_glyph_draws`.
    pub non_eligible_glyph_instances: u64,
    /// Disqualification reason buckets for `non_eligible_glyph_draws`.
    pub reject_reasons: GlyphPackRejectReasons,

    // -- Planner split & bind telemetry --
    /// Visible spans split into per-pipeline runs by `emit_span_draws`.
    pub split_spans: u64,
    /// Visible spans drawn unsplit on the fallback pipeline.
    pub unsplit_spans: u64,
    /// `pass.set_pipeline` calls inside `draw_instances`.
    pub pipeline_binds: u64,
    /// `pass.set_bind_group` calls inside `draw_instances`.
    pub bind_group_binds: u64,
    /// `pass.set_vertex_buffer` calls inside `draw_instances`.
    pub vertex_buffer_binds: u64,

    // -- Emitted byte comparison (128 B wide vs hypothetical 24 B compact) --
    /// Wide bytes for all emitted instances (`emitted_instances * 128`).
    pub current_emitted_instance_bytes: u64,
    /// Wide bytes for all emitted glyph instances (`emitted_glyph_instances * 128`).
    pub current_emitted_glyph_bytes: u64,
    /// Hypothetical glyph vertex bytes if eligible whole draws use `24 B`/glyph and non-eligible
    /// glyph draws stay `128 B`/glyph.
    pub hypothetical_compact_glyph_bytes: u64,
    /// Style-table uniform bytes for eligible whole draws (`compact_style_entries * 64`).
    pub hypothetical_style_table_bytes: u64,
    /// Gross vertex-byte reduction (`eligible_whole_draw_glyphs * 104`).
    pub gross_glyph_bytes_saved: u64,

    // -- Actual GPU instance upload traffic & capacities (from `upload.rs`) --
    /// Actual instance spans written via `write_span` / `write_patched` (zero on unchanged frames).
    pub actual_upload_spans: u64,
    /// Actual instances written to the GPU instance buffer.
    pub actual_upload_instances: u64,
    /// Actual bytes written to the GPU instance buffer (`actual_upload_instances * 128`).
    pub actual_upload_bytes: u64,
    /// Peak observed CPU shadow `Uploads::instances` capacity in bytes.
    pub cpu_instances_cap_bytes: u64,
    /// Peak observed GPU `Renderer::instances` vertex buffer capacity in bytes.
    pub gpu_instances_cap_bytes: u64,
    /// Staging direct writes observed across tracked instance uploads.
    pub staging_direct_writes: u64,
    /// Staging non-direct writes observed across tracked instance uploads.
    pub staging_staged_writes: u64,
}

#[inline]
fn run_len_bucket(len: u64) -> usize {
    match len {
        0 | 1 => 0,
        2..=4 => 1,
        5..=8 => 2,
        9..=16 => 3,
        17..=32 => 4,
        33..=64 => 5,
        65..=256 => 6,
        _ => 7,
    }
}

impl GlyphPackStats {
    pub const fn new() -> Self {
        Self {
            logical: LogicalGlyphStats::new(),
            emitted_draws: 0,
            emitted_instances: 0,
            emitted_glyph_instances: 0,
            eligible_gray_glyph_instances: 0,
            eligible_whole_draw_runs: 0,
            eligible_whole_draw_glyphs: 0,
            eligible_pinned_glyph_runs: 0,
            eligible_pinned_glyphs: 0,
            compact_style_entries: 0,
            eligible_run_len_histogram: [0; 8],
            non_eligible_glyph_draws: 0,
            non_eligible_glyph_instances: 0,
            reject_reasons: GlyphPackRejectReasons::new(),
            split_spans: 0,
            unsplit_spans: 0,
            pipeline_binds: 0,
            bind_group_binds: 0,
            vertex_buffer_binds: 0,
            current_emitted_instance_bytes: 0,
            current_emitted_glyph_bytes: 0,
            hypothetical_compact_glyph_bytes: 0,
            hypothetical_style_table_bytes: 0,
            gross_glyph_bytes_saved: 0,
            actual_upload_spans: 0,
            actual_upload_instances: 0,
            actual_upload_bytes: 0,
            cpu_instances_cap_bytes: 0,
            gpu_instances_cap_bytes: 0,
            staging_direct_writes: 0,
            staging_staged_writes: 0,
        }
    }

    /// Whole-draw eligible glyph percentage (`100 * eligible_whole_draw_glyphs /
    /// emitted_glyph_instances`), or `None` when no glyphs were emitted.
    pub fn eligible_glyph_pct(&self) -> Option<f64> {
        if self.emitted_glyph_instances == 0 {
            return None;
        }
        Some(100.0 * self.eligible_whole_draw_glyphs as f64 / self.emitted_glyph_instances as f64)
    }

    /// Hypothetical net glyph bytes including deduplicated `64 B` uniform style-table entries.
    pub const fn hypothetical_net_glyph_bytes(&self) -> u64 {
        self.hypothetical_compact_glyph_bytes
            .saturating_add(self.hypothetical_style_table_bytes)
    }

    /// Hypothetical fixed `4 KiB` uniform block bytes if every eligible draw binds a full
    /// `COMPACT_MAX_STYLES × 64 B` block.
    pub const fn hypothetical_fixed_block_style_bytes(&self) -> u64 {
        self.eligible_whole_draw_runs
            .saturating_mul(COMPACT_MAX_STYLES as u64 * COMPACT_STYLE_ENTRY_BYTES)
    }

    /// Net glyph byte savings after subtracting packed `64 B` uniform style-table bytes.
    pub const fn net_glyph_bytes_saved(&self) -> u64 {
        self.current_emitted_glyph_bytes
            .saturating_sub(self.hypothetical_net_glyph_bytes())
    }

    /// Classifies and records one emitted draw `(run, slot)` right before `pass.draw(0..4, run)`.
    ///
    /// Performs zero heap allocations: deduplicates up to `COMPACT_MAX_STYLES` unique styles in a
    /// stack array with an `O(1)` consecutive-glyph fast hit.
    pub(super) fn record_emitted_draw(
        &mut self,
        instances: &[Instance],
        run: std::ops::Range<u32>,
        slot: RunPipeline,
        eligible_window_pass: bool,
        expected_page: u32,
    ) {
        let len = run.len() as u64;
        if len == 0 {
            return;
        }
        self.emitted_draws += 1;
        self.emitted_instances += len;
        self.current_emitted_instance_bytes += len * WIDE_INSTANCE_BYTES;

        let start = run.start as usize;
        let end = run.end as usize;
        let in_bounds = start.min(instances.len())..end.min(instances.len());

        let mut draw_glyphs = 0u64;
        let mut draw_eligible_gray = 0u64;
        let mut flags = 0u8;
        let mut styles = [GlyphStyleKey::ZERO; COMPACT_MAX_STYLES];
        let mut style_count = 0usize;
        let mut style_overflow = false;

        for inst in &instances[in_bounds] {
            match classify_glyph_instance(inst, Some(expected_page)) {
                GlyphInstanceClass::EligibleGrayGlyph(key) => {
                    draw_glyphs += 1;
                    draw_eligible_gray += 1;
                    if !style_overflow {
                        if style_count > 0 && styles[style_count - 1] == key {
                            // Common fast path: adjacent glyphs share fill, clip, fade, and gamma.
                        } else if !styles[..style_count].contains(&key) {
                            if style_count < COMPACT_MAX_STYLES {
                                styles[style_count] = key;
                                style_count += 1;
                            } else {
                                style_overflow = true;
                            }
                        }
                    }
                }
                GlyphInstanceClass::SubpixelLcd => {
                    draw_glyphs += 1;
                    flags |= FLAG_SUBPIXEL_LCD;
                }
                GlyphInstanceClass::RotatedOrTransformed => {
                    draw_glyphs += 1;
                    flags |= FLAG_ROTATED_TRANSFORMED;
                }
                GlyphInstanceClass::ClipFade => {
                    draw_glyphs += 1;
                    flags |= FLAG_GRADIENT_CLIP_FADE;
                }
                GlyphInstanceClass::InvalidOrOtherGlyph => {
                    draw_glyphs += 1;
                    flags |= FLAG_INVALID_GLYPH;
                }
                GlyphInstanceClass::NonGlyph(kind) => {
                    flags |= FLAG_MIXED_NON_GLYPH;
                    if kind == Some(Kind::Image) {
                        flags |= FLAG_COLOR_EMOJI;
                    } else if matches!(kind, Some(Kind::Gradient | Kind::Radial)) {
                        flags |= FLAG_GRADIENT_CLIP_FADE;
                    }
                }
            }
        }
        if end > instances.len() {
            flags |= FLAG_MIXED_NON_GLYPH;
        }

        if draw_glyphs == 0 {
            return;
        }

        self.emitted_glyph_instances += draw_glyphs;
        self.eligible_gray_glyph_instances += draw_eligible_gray;
        self.current_emitted_glyph_bytes += draw_glyphs * WIDE_INSTANCE_BYTES;

        let whole_draw_eligible =
            eligible_window_pass && flags == 0 && !style_overflow && draw_glyphs == len;
        if whole_draw_eligible {
            self.eligible_whole_draw_runs += 1;
            self.eligible_whole_draw_glyphs += draw_glyphs;
            if slot == RunPipeline::PinnedGlyph {
                self.eligible_pinned_glyph_runs += 1;
                self.eligible_pinned_glyphs += draw_glyphs;
            }
            let styles_u64 = style_count as u64;
            self.compact_style_entries += styles_u64;
            self.eligible_run_len_histogram[run_len_bucket(draw_glyphs)] += 1;
            self.hypothetical_compact_glyph_bytes += draw_glyphs * COMPACT_GLYPH_BYTES;
            self.hypothetical_style_table_bytes += styles_u64 * COMPACT_STYLE_ENTRY_BYTES;
            self.gross_glyph_bytes_saved += draw_glyphs * GLYPH_PACK_SAVED_BYTES_PER_GLYPH;
        } else {
            self.non_eligible_glyph_draws += 1;
            self.non_eligible_glyph_instances += draw_glyphs;
            self.hypothetical_compact_glyph_bytes += draw_glyphs * WIDE_INSTANCE_BYTES;
            if (flags & FLAG_SUBPIXEL_LCD) != 0 {
                self.reject_reasons.subpixel_lcd.record(draw_glyphs);
            }
            if (flags & FLAG_ROTATED_TRANSFORMED) != 0 {
                self.reject_reasons.rotated_transformed.record(draw_glyphs);
            }
            if (flags & FLAG_COLOR_EMOJI) != 0 {
                self.reject_reasons.color_emoji.record(draw_glyphs);
            }
            if (flags & FLAG_GRADIENT_CLIP_FADE) != 0 {
                self.reject_reasons.gradient_clip_fade.record(draw_glyphs);
            }
            if (flags & FLAG_MIXED_NON_GLYPH) != 0 {
                self.reject_reasons.mixed_with_non_glyph.record(draw_glyphs);
            }
            if style_overflow {
                self.reject_reasons.style_table_overflow.record(draw_glyphs);
            }
            if !eligible_window_pass {
                self.reject_reasons.non_plain_pass.record(draw_glyphs);
            }
            if (flags & FLAG_INVALID_GLYPH) != 0 {
                self.reject_reasons
                    .invalid_or_other_glyph
                    .record(draw_glyphs);
            }
        }
    }

    /// Merges another [`GlyphPackStats`] snapshot into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.logical.merge(other.logical);
        self.emitted_draws += other.emitted_draws;
        self.emitted_instances += other.emitted_instances;
        self.emitted_glyph_instances += other.emitted_glyph_instances;
        self.eligible_gray_glyph_instances += other.eligible_gray_glyph_instances;
        self.eligible_whole_draw_runs += other.eligible_whole_draw_runs;
        self.eligible_whole_draw_glyphs += other.eligible_whole_draw_glyphs;
        self.eligible_pinned_glyph_runs += other.eligible_pinned_glyph_runs;
        self.eligible_pinned_glyphs += other.eligible_pinned_glyphs;
        self.compact_style_entries += other.compact_style_entries;
        for (dst, src) in self
            .eligible_run_len_histogram
            .iter_mut()
            .zip(other.eligible_run_len_histogram)
        {
            *dst += src;
        }
        self.non_eligible_glyph_draws += other.non_eligible_glyph_draws;
        self.non_eligible_glyph_instances += other.non_eligible_glyph_instances;
        self.reject_reasons.merge(&other.reject_reasons);
        self.split_spans += other.split_spans;
        self.unsplit_spans += other.unsplit_spans;
        self.pipeline_binds += other.pipeline_binds;
        self.bind_group_binds += other.bind_group_binds;
        self.vertex_buffer_binds += other.vertex_buffer_binds;
        self.current_emitted_instance_bytes += other.current_emitted_instance_bytes;
        self.current_emitted_glyph_bytes += other.current_emitted_glyph_bytes;
        self.hypothetical_compact_glyph_bytes += other.hypothetical_compact_glyph_bytes;
        self.hypothetical_style_table_bytes += other.hypothetical_style_table_bytes;
        self.gross_glyph_bytes_saved += other.gross_glyph_bytes_saved;
        self.actual_upload_spans += other.actual_upload_spans;
        self.actual_upload_instances += other.actual_upload_instances;
        self.actual_upload_bytes += other.actual_upload_bytes;
        self.cpu_instances_cap_bytes = self
            .cpu_instances_cap_bytes
            .max(other.cpu_instances_cap_bytes);
        self.gpu_instances_cap_bytes = self
            .gpu_instances_cap_bytes
            .max(other.gpu_instances_cap_bytes);
        self.staging_direct_writes += other.staging_direct_writes;
        self.staging_staged_writes += other.staging_staged_writes;
    }

    /// Formats a single-line telemetry summary suitable for `frame-profile` logs.
    pub fn format_summary(&self) -> String {
        let pct = match self.eligible_glyph_pct() {
            Some(p) => format!("{p:.1}%"),
            None => "n/a".to_owned(),
        };
        let r = &self.reject_reasons;
        format!(
            "draws={} inst={} glyphs={} gray_elig={} whole_runs={}/{} ({pct}) \
             non_elig={}/{} [lcd={}/{} rot={}/{} emoji={}/{} fade={}/{} mixed={}/{} \
             style_ovf={}/{} pass={}/{} other={}/{}] \
             bytes={}B->{}B+{}B(style) save={}B(gross)/{}B(net) \
             spans=split:{}/unsplit:{} binds=pipe:{}/bg:{}/vb:{} \
             upload={}spans/{}B cap=cpu:{}B/gpu:{}B",
            self.emitted_draws,
            self.emitted_instances,
            self.emitted_glyph_instances,
            self.eligible_gray_glyph_instances,
            self.eligible_whole_draw_runs,
            self.eligible_whole_draw_glyphs,
            self.non_eligible_glyph_draws,
            self.non_eligible_glyph_instances,
            r.subpixel_lcd.draws,
            r.subpixel_lcd.glyphs,
            r.rotated_transformed.draws,
            r.rotated_transformed.glyphs,
            r.color_emoji.draws,
            r.color_emoji.glyphs,
            r.gradient_clip_fade.draws,
            r.gradient_clip_fade.glyphs,
            r.mixed_with_non_glyph.draws,
            r.mixed_with_non_glyph.glyphs,
            r.style_table_overflow.draws,
            r.style_table_overflow.glyphs,
            r.non_plain_pass.draws,
            r.non_plain_pass.glyphs,
            r.invalid_or_other_glyph.draws,
            r.invalid_or_other_glyph.glyphs,
            self.current_emitted_glyph_bytes,
            self.hypothetical_compact_glyph_bytes,
            self.hypothetical_style_table_bytes,
            self.gross_glyph_bytes_saved,
            self.net_glyph_bytes_saved(),
            self.split_spans,
            self.unsplit_spans,
            self.pipeline_binds,
            self.bind_group_binds,
            self.vertex_buffer_binds,
            self.actual_upload_spans,
            self.actual_upload_bytes,
            self.cpu_instances_cap_bytes,
            self.gpu_instances_cap_bytes,
        )
    }
}

/// Per-renderer telemetry holder gated by a single relaxed atomic flag so disabled renderers
/// never acquire locks or inspect instance slices.
pub(in crate::render) struct GlyphPackRecorder {
    enabled: AtomicBool,
    stats: Mutex<GlyphPackStats>,
}

impl Default for GlyphPackRecorder {
    fn default() -> Self {
        #[cfg(feature = "frame-profile")]
        let enabled = crate::render::glyph_pack_env_enabled();
        #[cfg(not(feature = "frame-profile"))]
        let enabled = false;
        Self {
            enabled: AtomicBool::new(enabled),
            stats: Mutex::new(GlyphPackStats::new()),
        }
    }
}

impl GlyphPackRecorder {
    #[inline]
    pub(in crate::render) fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub(in crate::render) fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    pub(in crate::render) fn merge(&self, local: &GlyphPackStats) {
        if let Ok(mut guard) = self.stats.lock() {
            guard.merge(local);
        }
    }

    pub(in crate::render) fn snapshot(&self) -> GlyphPackStats {
        self.stats.lock().map(|g| *g).unwrap_or_default()
    }

    pub(in crate::render) fn take(&self) -> GlyphPackStats {
        self.stats
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default()
    }

    pub(in crate::render) fn reset(&self) {
        if let Ok(mut guard) = self.stats.lock() {
            *guard = GlyphPackStats::new();
        }
    }
}
