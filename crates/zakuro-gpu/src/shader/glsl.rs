//! a vertex shader program turned into GLSL ahead of time, doing op for op what shade.vert does interpreting it,
//! so the GPU runs the title's instructions instead of an interpreter
//! everything the program fixes gets worked out here (the instructions, their swizzles and masks,
//! where each input sits and where each output goes),
//! only what changes from draw to draw (the float uniforms and the viewport) gets read as it runs
//!
//! a program w/o flow instructions becomes straight code
//! one w/ them becomes runs of instructions between the addrs execution can come in at,
//! w/ shade.vert's block stack between them, so calls, ifs, loops, jumps and breaks act exactly like interpreted,
//! weird ones too
//!
//! what the draw fixes too gets folded in: the bool registers the bool flow
//! instructions read and the integer registers the loops read, the values
//! baked into the branches and the loop bounds, a shader per value of what it
//! folds, the draw's key carrying the folded values. Every register the code
//! touches is a scalar of its own, not a slot in an array nothing can tell apart

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write;
use std::sync::Arc;

use super::isa::OpCode;
use super::{Op, Operand, Program, ShaderUnit, PROGRAM_SIZE};

/// the semantics shade.vert's main reads, one per output component
pub(crate) const SEMANTICS: usize = 24;

/// the words the Shading block a translated program reads out of holds:
/// the float uniforms, the integer ones, the bools and entry, the semantics,
/// the depth map and viewport, then where each input register finds its attribute
pub(crate) const SHADING_WORDS: usize = 96 * 4 + 4 * 4 + 4 + 24 + 4 + 4 + 16 * 4 + 16 * 4;


/// executed instructions after which shade.vert gives up on a program
/// the translation counts a run's at its start,
/// and stops a run that crosses the limit b4 it writes an output shade.vert wouldn't have,
/// what it ran past the limit till then only touching what nobody reads after
const BUDGET: u32 = 0x10000;

/// the addr an end sends execution to, past any block's end
const FINISHED: u32 = u32::MAX;

/// reachable instructions past which a program stays interpreted
/// real ones are way shorter, but execution falling into the words after a program runs to the end of the program
/// memory, and a shader that long takes ages to compile
const LONGEST: usize = 1024;

/// the blocks shade.vert's stack holds, pushes past them get dropped
const BLOCK_LIMIT: usize = 16;

/// the states (where execution is and the blocks open) the translation follows a program thru b4 it leaves it to the interpreter
const STATES: usize = 1 << 16;

impl ShaderUnit {
    /// the program from its entry point translated, like translate does
    #[cfg(all(test, feature = "vulkan"))]
    pub(crate) fn translate(&self, semantics: &[u32; SEMANTICS]) -> Result<String, String> {
        let program = self.prepared().ok_or("the program was not prepared")?;
        translate(&program, self.entry_point, semantics)
    }

    /// the program translated for the OpenGL rasterizer's vertex stage, its
    /// varyings named like the uber fragment shader reads them, the draw's own
    /// bool and integer uniforms folded in, which the folded branches and loops
    /// bake into the code
    pub(crate) fn translate_gl(&self, semantics: &[u32; SEMANTICS]) -> Result<String, String> {
        let program = self.prepared().ok_or("the program was not prepared")?;
        translate_gl(&program, self.entry_point, semantics, Some(Specialization::of(self)))
    }

    /// the program as prepare decoded it, to translate it elsewhere
    pub(crate) fn prepared(&self) -> Option<Arc<Program>> {
        self.decoded.clone()
    }
}

/// a program from an entry point as a GLSL vertex shader w/ shade.vert's interface,
/// its outputs going where semantics says, the output register times four plus the component for each,
/// or MISSING or ZERO like hardware.rs has them
#[cfg(feature = "vulkan")]
pub(crate) fn translate(program: &Program, entry_point: u32, semantics: &[u32; SEMANTICS]) -> Result<String, String> {
    let translator = Translator::new(program, entry_point, None)?;
    let length: usize = translator.runs.values().map(|run| run.length() as usize).sum();
    if length > LONGEST {
        return Err(format!("{length} reachable instructions, more than {LONGEST}"));
    }
    Ok(translator.shader(semantics))
}

/// the same program as a vertex shader for the OpenGL rasterizer: the same GLSL
/// under run(), reading its inputs out of the same storage block layout, with
/// the outputs named like the uber fragment shader reads them and the position
/// placed like the software rasterizer's to_screen places it
pub(crate) fn translate_gl(
    program: &Program,
    entry_point: u32,
    semantics: &[u32; SEMANTICS],
    spec: Option<Specialization>,
) -> Result<String, String> {
    let translator = Translator::new(program, entry_point, spec)?;
    let length: usize = translator.runs.values().map(|run| run.length() as usize).sum();
    if length > LONGEST {
        return Err(format!("{length} reachable instructions, more than {LONGEST}"));
    }
    Ok(translator.shader_gl(semantics))
}

/// a vertex shader in GLSL to SPIR-V for vkCreateShaderModule, or why not
/// naga can panic on some inputs, so a panic is an error too, and the caller keeps the interpreter to fall back on
#[cfg(feature = "vulkan")]
pub(crate) fn compile(source: &str) -> Result<Vec<u32>, String> {
    use naga::back::spv;
    use naga::front::glsl;
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    let run = || -> Result<Vec<u32>, String> {
        let module = glsl::Frontend::default()
            .parse(&glsl::Options::from(naga::ShaderStage::Vertex), source)
            .map_err(|errors| errors.emit_to_string_with_path(source, "translated vertex shader"))?;
        let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .map_err(|error| error.emit_to_string_with_path(source, "translated vertex shader"))?;
        let options = spv::Options {
            // no newer, naga's private arrays carry a stride later versions reject
            lang_version: (1, 0),
            // the default flags flip y like WebGPU wants and label everything
            flags: spv::WriterFlags::empty(),
            // the default counts every loop's iterations
            force_loop_bounding: false,
            ..spv::Options::default()
        };
        let pipeline = spv::PipelineOptions { shader_stage: naga::ShaderStage::Vertex, entry_point: "main".into() };
        spv::write_vec(&module, &info, &options, Some(&pipeline)).map_err(|error| error.to_string())
    };
    std::panic::catch_unwind(run).unwrap_or_else(|_| Err("naga panicked".to_owned()))
}

/// the values a translation folds in: the bool registers' bits, which the program's bool flow
/// instructions read, and the integer registers' loop parameters, which its loops read. The
/// folded branches come out as straight code and the folded loops out w/ their own bounds,
/// so a shader is made per value of what it folds, and the draw's key carries the folded
/// values, a changed uniform making a different shader instead of a wrong one
#[derive(Clone, Copy)]
pub(crate) struct Specialization {
    bools: u16,
    /// each integer register's rounds past the first, its start and its step
    integers: [[u8; 3]; 4],
}

impl Specialization {
    /// the draw's own values, off the unit the command list filled in
    fn of(unit: &ShaderUnit) -> Specialization {
        Specialization {
            bools: unit.bool_uniforms,
            integers: std::array::from_fn(|register| {
                let values = unit.int_uniforms[register];
                [values[0], values[1], values[2]]
            }),
        }
    }
}

/// instructions from one addr up to the next place execution can come in at or go elsewhere
struct Run {
    /// the arithmetic instructions, by addr
    body: Vec<u32>,
    exit: Exit,
}

#[derive(Clone, Copy)]
enum Exit {
    /// on to the next addr, maybe past the program
    Fall(u32),
    End,
    /// the flow instruction at an addr
    Flow(u32),
}

impl Run {
    /// the instructions it runs, as shade.vert counts them
    fn length(&self) -> u32 {
        self.body.len() as u32 + u32::from(!matches!(self.exit, Exit::Fall(_)))
    }
}

struct Translator<'a> {
    ops: &'a [Op],
    /// the input registers stage_shading packs, those any word reads
    packed: u16,
    entry: u32,
    /// the runs execution can reach, by their first address
    runs: BTreeMap<u32, Run>,
    /// the input registers the reachable code reads
    read: u16,
    /// whether any uniform read goes thru an addr register, which alone needs the bounds-checked read
    indexed_uniforms: bool,
    /// the uniform values folded in, none when the flow conditions stay runtime reads
    spec: Option<Specialization>,
    /// the temporary registers the reachable code reads or writes, one bit each,
    /// the scalars the code keeps its values in instead of an array
    temps_used: u16,
    /// the output registers the reachable code writes, one bit each
    outputs_written: u16,
}

impl<'a> Translator<'a> {
    fn new(program: &'a Program, entry: u32, spec: Option<Specialization>) -> Result<Translator<'a>, String> {
        let ops = &program.ops[..];
        // split where any word could send execution, find what's reachable,
        // then split again only where the reachable flow sends it,
        // words of earlier programs left in memory don't cut it up anymore
        let everywhere = starts(ops, entry, 0..ops.len() as u32);
        let first = reachable(ops, &everywhere, entry, spec)?;
        let flows: Vec<u32> = first
            .values()
            .filter_map(|run| match run.exit {
                Exit::Flow(at) => Some(at),
                _ => None,
            })
            .collect();
        let runs = reachable(ops, &starts(ops, entry, flows), entry, spec)?;
        // what the reachable code reads, worked out once, the same instructions
        // the emissions would touch: the packed input registers, whether any
        // uniform read goes thru an addr register, and which temporary and
        // output registers the scalars stand in for
        let mut read = 0u16;
        let mut indexed_uniforms = false;
        let mut temps_used = 0u16;
        let mut outputs_written = 0u16;
        for run in runs.values() {
            for address in &run.body {
                let op = &ops[*address as usize];
                let sources = match op.opcode {
                    OpCode::Mad | OpCode::MadI => 3,
                    OpCode::Add
                    | OpCode::Dp3
                    | OpCode::Dp4
                    | OpCode::Dph
                    | OpCode::DphI
                    | OpCode::Dst
                    | OpCode::DstI
                    | OpCode::Mul
                    | OpCode::Sge
                    | OpCode::SgeI
                    | OpCode::Slt
                    | OpCode::SltI
                    | OpCode::Max
                    | OpCode::Min
                    | OpCode::Cmp => 2,
                    OpCode::Ex2
                    | OpCode::Lg2
                    | OpCode::LitP
                    | OpCode::Flr
                    | OpCode::Rcp
                    | OpCode::Rsq
                    | OpCode::Mov
                    | OpCode::Mova => 1,
                    _ => continue,
                };
                let mask = mask(op.mask);
                let effect = match op.opcode {
                    OpCode::Mova => op.mask & 0b1100 != 0,
                    OpCode::Cmp | OpCode::LitP => true,
                    _ => !mask.is_empty(),
                };
                if !effect {
                    continue;
                }
                for source in &op.sources[..sources] {
                    if source.register < 0x10 && program.inputs & (1 << source.register) != 0 {
                        read |= 1 << source.register;
                    }
                    if (0x10..0x20).contains(&source.register) {
                        temps_used |= 1 << (source.register - 0x10);
                    }
                    indexed_uniforms |= source.register >= 0x20 && source.index != 0;
                }
                // the registers a write lands in, the address and condition the only writes past them
                if !matches!(op.opcode, OpCode::Mova | OpCode::Cmp) && op.opcode.writes() && !mask.is_empty() {
                    if op.destination < 0x10 {
                        outputs_written |= 1 << op.destination;
                    } else {
                        temps_used |= 1 << (op.destination - 0x10);
                    }
                }
            }
        }
        Ok(Translator {
            ops,
            packed: program.inputs,
            entry,
            runs,
            read,
            indexed_uniforms,
            spec,
            temps_used,
            outputs_written,
        })
    }

    /// is anything reachable a flow instruction, that needs the block stack, otherwise the program runs straight to its end
    fn flows(&self) -> bool {
        self.runs.values().any(|run| matches!(run.exit, Exit::Flow(_)))
    }

    /// the program's run(), its instructions and the block stack when it has
    /// flow, both flavors of the shader assembling around what this returns
    fn run(mut self) -> (String, bool) {
        let flows = self.flows();
        let mut body = String::new();
        if flows {
            self.dispatch(&mut body);
        } else {
            self.straight(&mut body);
        }
        let mut out = String::new();
        if flows {
            out.push_str(BLOCKS);
        }
        out.push_str("void run() {\n");
        // the inputs the code reads, each worked out once from the arrays like the draw's attributes say
        for register in (0..16).filter(|register| self.read & (1 << register) != 0) {
            let _ = writeln!(out, "    vec4 v{register} = input_register({register}u);");
        }
        out.push_str(&body);
        out.push_str("}\n\n");
        (out, flows)
    }

    /// the shade.vert flavor: its outputs and its depth mapped by the depth map
    #[cfg(feature = "vulkan")]
    fn shader(mut self, semantics: &[u32; SEMANTICS]) -> String {
        let outputs = self.outputs_written | semantic_registers(semantics);
        match Structured::new(&self).emit() {
            Ok((functions, body, done_used)) => {
                let mut out = String::with_capacity(body.len() + functions.len() + 8192);
                out.push_str(&header(self.read != 0, self.indexed_uniforms));
                out.push_str(&scalar_registers(self.temps_used, outputs));
                out.push_str(&self.structured_run(&functions, &body, done_used));
                out.push_str("void main() {\n");
                out.push_str(&scalar_inits(self.temps_used, outputs));
                out.push_str(&structured_state(done_used));
                let component = |which: usize, missing: &str| semantic(semantics[which], missing);
                let vector = |range: std::ops::Range<usize>, missing: &str| {
                    range
                        .map(|which| component(which, missing))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let _ = writeln!(out, "    vec4 position = vec4({});", vector(0..4, "0.0"));
                out.push_str(EPILOGUE);
                let _ = writeln!(out, "    out_color = vec4({});", vector(4..8, "1.0"));
                let _ = writeln!(out, "    out_texcoords01 = vec4({});", vector(8..12, "0.0"));
                let _ = writeln!(out, "    out_texcoord2 = vec2({});", vector(12..14, "0.0"));
                out.push_str(
                    "    out_depth = position.z / position.w * depth_map.x + depth_map.y;\n",
                );
                let _ = writeln!(out, "    out_quaternion = vec4({});", vector(14..18, "0.0"));
                out.push_str("}\n");
                out
            }
            Err(_) => self.machine(semantics),
        }
    }

    /// the OpenGL rasterizer's flavor: the varyings its uber fragment shader
    /// reads, the depth left raw for the fragment's own scale and offset, and
    /// the position placed like to_screen places it, an upside down buffer's
    /// rows flipped here, z kept in the PICA's -w..0, which GL's own clip and
    /// the fragment's near-side discard cut to the volume the PICA draws
    fn shader_gl(mut self, semantics: &[u32; SEMANTICS]) -> String {
        let outputs = self.outputs_written | semantic_registers(semantics);
        match Structured::new(&self).emit() {
            Ok((functions, body, done_used)) => {
                let mut out = String::with_capacity(body.len() + functions.len() + 8192);
                out.push_str(&header_gl(self.read != 0, self.indexed_uniforms));
                out.push_str(&scalar_registers(self.temps_used, outputs));
                out.push_str(&self.structured_run(&functions, &body, done_used));
                out.push_str("void main() {\n");
                out.push_str(&scalar_inits(self.temps_used, outputs));
                out.push_str(&structured_state(done_used));
                let component = |which: usize, missing: &str| semantic(semantics[which], missing);
                let vector = |range: std::ops::Range<usize>, missing: &str| {
                    range
                        .map(|which| component(which, missing))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let _ = writeln!(out, "    vec4 position = vec4({});", vector(0..4, "0.0"));
                out.push_str(EPILOGUE_GL);
                let _ = writeln!(out, "    vertex_color = vec4({});", vector(4..8, "1.0"));
                let _ = writeln!(
                    out,
                    "    uv0 = vec2({}, {});",
                    component(8, "0.0"),
                    component(9, "0.0")
                );
                let _ = writeln!(
                    out,
                    "    uv1 = vec2({}, {});",
                    component(10, "0.0"),
                    component(11, "0.0")
                );
                let _ = writeln!(
                    out,
                    "    uv2 = vec2({}, {});",
                    component(12, "0.0"),
                    component(13, "0.0")
                );
                let _ = writeln!(out, "    pica_depth = position.z / position.w;");
                let _ = writeln!(out, "    pica_inverse_w = 1.0 / position.w;");
                let _ = writeln!(out, "    q0 = {};", component(21, "1.0"));
                let _ = writeln!(out, "    quaternion = vec4({});", vector(14..18, "0.0"));
                let _ = writeln!(out, "    view = vec3({});", vector(18..21, "0.0"));
                out.push_str("}\n");
                out
            }
            // the machine, for the programs whose flow no tree carries
            Err(_) => self.machine_gl(semantics),
        }
    }

    /// everything before main() for the structured flavor: the globals the budget
    /// and done ride in, the inputs the code reads, the subroutines, and run()
    /// w/ the inputs filled in — the input registers are globals like shade.vert
    /// keeps them, the subroutines' bodies reading them like run() does
    fn structured_run(&self, functions: &str, body: &str, done_used: bool) -> String {
        let mut out = String::with_capacity(body.len() + functions.len() + 512);
        out.push_str("\nuint budget;\n");
        if done_used {
            out.push_str("bool done;\n");
        }
        for register in (0..16).filter(|register| self.read & (1 << register) != 0) {
            let _ = writeln!(out, "vec4 v{register};");
        }
        out.push('\n');
        out.push_str(functions);
        out.push_str("void run() {\n");
        // the inputs the code reads, each worked out once from the arrays like the draw's attributes say
        for register in (0..16).filter(|register| self.read & (1 << register) != 0) {
            let _ = writeln!(out, "    v{register} = input_register({register}u);");
        }
        out.push_str(body);
        out.push_str("}\n\n");
        out
    }

    /// the machine the structured translation falls back on, shade.vert's own shape
    #[cfg(feature = "vulkan")]
    fn machine(mut self, semantics: &[u32; SEMANTICS]) -> String {
        let outputs = self.outputs_written | semantic_registers(semantics);
        let temps = self.temps_used;
        let (needs_inputs, needs_uniform_at) = (self.read != 0, self.indexed_uniforms);
        let (run, flows) = self.run();
        let mut out = String::with_capacity(run.len() + 8192);
        out.push_str(&header(needs_inputs, needs_uniform_at));
        out.push_str(&scalar_registers(temps, outputs));
        out.push_str(&run);
        out.push_str("void main() {\n");
        out.push_str(&scalar_inits(temps, outputs));
        out.push_str("    address = ivec3(0);\n");
        out.push_str("    condition = bvec2(false);\n");
        if flows {
            out.push_str("    blocks = 0;\n");
        }
        out.push_str("    run();\n");
        let component = |which: usize, missing: &str| semantic(semantics[which], missing);
        let vector = |range: std::ops::Range<usize>, missing: &str| {
            range
                .map(|which| component(which, missing))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(out, "    vec4 position = vec4({});", vector(0..4, "0.0"));
        out.push_str(EPILOGUE);
        let _ = writeln!(out, "    out_color = vec4({});", vector(4..8, "1.0"));
        let _ = writeln!(out, "    out_texcoords01 = vec4({});", vector(8..12, "0.0"));
        let _ = writeln!(out, "    out_texcoord2 = vec2({});", vector(12..14, "0.0"));
        out.push_str("    out_depth = position.z / position.w * depth_map.x + depth_map.y;\n");
        let _ = writeln!(out, "    out_quaternion = vec4({});", vector(14..18, "0.0"));
        let _ = writeln!(
            out,
            "    out_view = vec4({}, {});",
            vector(18..21, "0.0"),
            component(21, "1.0")
        );
        out.push_str("}\n");
        out
    }

    /// the machine the structured translation falls back on, the interpreter's
    /// own shape, the run picked by addr and the block stack between the runs
    fn machine_gl(mut self, semantics: &[u32; SEMANTICS]) -> String {
        let outputs = self.outputs_written | semantic_registers(semantics);
        let temps = self.temps_used;
        let (needs_inputs, needs_uniform_at) = (self.read != 0, self.indexed_uniforms);
        let (run, flows) = self.run();
        let mut out = String::with_capacity(run.len() + 8192);
        out.push_str(&header_gl(needs_inputs, needs_uniform_at));
        out.push_str(&scalar_registers(temps, outputs));
        out.push_str(&run);
        out.push_str("void main() {\n");
        out.push_str(&scalar_inits(temps, outputs));
        out.push_str("    address = ivec3(0);\n");
        out.push_str("    condition = bvec2(false);\n");
        if flows {
            out.push_str("    blocks = 0;\n");
        }
        out.push_str("    run();\n");
        let component = |which: usize, missing: &str| semantic(semantics[which], missing);
        let vector = |range: std::ops::Range<usize>, missing: &str| {
            range
                .map(|which| component(which, missing))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(out, "    vec4 position = vec4({});", vector(0..4, "0.0"));
        out.push_str(EPILOGUE_GL);
        let _ = writeln!(out, "    vertex_color = vec4({});", vector(4..8, "1.0"));
        let _ = writeln!(
            out,
            "    uv0 = vec2({}, {});",
            component(8, "0.0"),
            component(9, "0.0")
        );
        let _ = writeln!(
            out,
            "    uv1 = vec2({}, {});",
            component(10, "0.0"),
            component(11, "0.0")
        );
        let _ = writeln!(
            out,
            "    uv2 = vec2({}, {});",
            component(12, "0.0"),
            component(13, "0.0")
        );
        let _ = writeln!(out, "    pica_depth = position.z / position.w;");
        let _ = writeln!(out, "    pica_inverse_w = 1.0 / position.w;");
        let _ = writeln!(out, "    q0 = {};", component(21, "1.0"));
        let _ = writeln!(out, "    quaternion = vec4({});", vector(14..18, "0.0"));
        let _ = writeln!(out, "    view = vec3({});", vector(18..21, "0.0"));
        out.push_str("}\n");
        out
    }

    /// a program w/o flow, its runs one after another from the entry
    fn straight(&mut self, out: &mut String) {
        let mut at = self.entry;
        while let Some(run) = self.runs.get(&at) {
            let (body, exit) = (run.body.clone(), run.exit);
            for address in body {
                self.instruction(out, address, "    ");
            }
            match exit {
                Exit::Fall(next) => at = next,
                _ => break,
            }
        }
    }

    /// a program w/ flow, its runs picked by addr, the block stack handled between them like shade.vert handles it between instructions
    /// every addr a block can end at starts a run, so no end goes by unseen
    fn dispatch(&mut self, out: &mut String) {
        let _ = writeln!(out, "    uint pc = {}u;", self.entry);
        out.push_str("    uint budget = 0u;\n");
        out.push_str("    while (true) {\n");
        out.push_str(BLOCK_ENDS);
        let _ = writeln!(out, "        if (pc >= {PROGRAM_SIZE}u || budget >= {BUDGET}u) {{");
        out.push_str("            return;\n");
        out.push_str("        }\n");
        out.push_str("        switch (pc) {\n");
        let starts: Vec<u32> = self.runs.keys().copied().collect();
        for start in starts {
            let run = &self.runs[&start];
            let (length, body, exit) = (run.length(), run.body.clone(), run.exit);
            let _ = writeln!(out, "        case {start}u:");
            let _ = writeln!(out, "            budget += {length}u;");
            for (i, address) in (0u32..).zip(body) {
                // shade.vert only runs instruction i of the run while the budget b4 the run plus i is under the limit
                let op = &self.ops[address as usize];
                if i > 0 && op.opcode.writes() && op.destination < 0x10 {
                    let _ = writeln!(out, "            if (budget >= {}u) {{", BUDGET + length - i);
                    out.push_str("                return;\n");
                    out.push_str("            }\n");
                }
                self.instruction(out, address, "            ");
            }
            match exit {
                Exit::Fall(next) => {
                    let _ = writeln!(out, "            pc = {next}u;");
                }
                Exit::End => {
                    let _ = writeln!(out, "            pc = {FINISHED}u;");
                }
                Exit::Flow(at) => self.flow(out, at),
            }
            out.push_str("            break;\n");
        }
        out.push_str("        default:\n");
        let _ = writeln!(out, "            pc = {FINISHED}u;");
        out.push_str("            break;\n");
        out.push_str("        }\n");
        out.push_str("    }\n");
    }

    /// a flow instruction, like shade.vert's run does it, the bool conditions
    /// folded where the translation got the bools to fold them w/
    fn flow(&self, out: &mut String, at: u32) {
        let op = &self.ops[at as usize];
        let (destination, count) = op.instruction.flow_target();
        let next = at + 1;
        let taken = self.taken(op);
        let indent = "            ";
        match op.opcode {
            OpCode::Call | OpCode::CallC | OpCode::CallU => {
                let _ = writeln!(out, "{indent}if ({taken}) {{");
                let _ = writeln!(out, "{indent}    pc = enter({destination}u, {count}u, {next}u);");
                let _ = writeln!(out, "{indent}}} else {{");
                let _ = writeln!(out, "{indent}    pc = {next}u;");
                let _ = writeln!(out, "{indent}}}");
            }
            OpCode::JmpC | OpCode::JmpU => {
                let _ = writeln!(out, "{indent}pc = {taken} ? {destination}u : {next}u;");
            }
            OpCode::IfU | OpCode::IfC => {
                // the body, then on past the else block, or the else block
                let body = destination - next.min(destination);
                let after = destination + count;
                let _ = writeln!(out, "{indent}if ({taken}) {{");
                let _ = writeln!(out, "{indent}    pc = enter({next}u, {body}u, {after}u);");
                let _ = writeln!(out, "{indent}}} else {{");
                let _ = writeln!(out, "{indent}    pc = enter({destination}u, {count}u, {after}u);");
                let _ = writeln!(out, "{indent}}}");
            }
            OpCode::Loop => {
                let integer = op.instruction.integer_index();
                let end = destination + 1;
                let _ = writeln!(out, "{indent}{{");
                match self.spec.map(|spec| spec.integers[integer as usize]) {
                    Some([count, start, step]) => {
                        // the loop's own rounds, start and step folded in, no integer register read
                        let _ = writeln!(out, "{indent}    address.z = {};", start as i32);
                        let _ = writeln!(out, "{indent}    if (blocks < 16) {{");
                        let _ = writeln!(out, "{indent}        block_end[blocks] = {end}u;");
                        let _ = writeln!(out, "{indent}        block_return[blocks] = {end}u;");
                        let _ = writeln!(out, "{indent}        block_repeat[blocks] = {count}u;");
                        let _ = writeln!(out, "{indent}        block_increment[blocks] = {};", step as i8 as i32);
                        let _ = writeln!(out, "{indent}        block_start[blocks] = {next}u;");
                        let _ = writeln!(out, "{indent}        block_loop[blocks] = true;");
                        let _ = writeln!(out, "{indent}        blocks++;");
                        let _ = writeln!(out, "{indent}    }}");
                    }
                    _ => {
                        let _ = writeln!(out, "{indent}    ivec4 integer = integers[{integer}];");
                        let _ = writeln!(out, "{indent}    address.z = integer.y;");
                        let _ = writeln!(out, "{indent}    if (blocks < 16) {{");
                        let _ = writeln!(out, "{indent}        block_end[blocks] = {end}u;");
                        let _ = writeln!(out, "{indent}        block_return[blocks] = {end}u;");
                        let _ = writeln!(out, "{indent}        block_repeat[blocks] = uint(integer.x);");
                        let _ = writeln!(out, "{indent}        block_increment[blocks] = integer.z;");
                        let _ = writeln!(out, "{indent}        block_start[blocks] = {next}u;");
                        let _ = writeln!(out, "{indent}        block_loop[blocks] = true;");
                        let _ = writeln!(out, "{indent}        blocks++;");
                        let _ = writeln!(out, "{indent}    }}");
                    }
                }
                let _ = writeln!(out, "{indent}    pc = {next}u;");
                let _ = writeln!(out, "{indent}}}");
            }
            OpCode::Break | OpCode::BreakC => {
                // out of the innermost loop and anything open inside it
                let _ = writeln!(out, "{indent}{{");
                let _ = writeln!(out, "{indent}    uint next = {next}u;");
                let _ = writeln!(out, "{indent}    if ({taken}) {{");
                let _ = writeln!(out, "{indent}        while (blocks > 0) {{");
                let _ = writeln!(out, "{indent}            blocks--;");
                let _ = writeln!(out, "{indent}            if (block_loop[blocks]) {{");
                let _ = writeln!(out, "{indent}                next = block_return[blocks];");
                let _ = writeln!(out, "{indent}                break;");
                let _ = writeln!(out, "{indent}            }}");
                let _ = writeln!(out, "{indent}        }}");
                let _ = writeln!(out, "{indent}    }}");
                let _ = writeln!(out, "{indent}    pc = next;");
                let _ = writeln!(out, "{indent}}}");
            }
            _ => unreachable!("only flow instructions end a run with flow"),
        }
    }

    /// an arithmetic instruction, like shade.vert's arithmetic and multiply_add do it, all its sources read b4 anything gets written
    fn instruction(&self, out: &mut String, at: u32, indent: &str) {
        use OpCode::*;
        let op = &self.ops[at as usize];
        let sources = match op.opcode {
            Mad | MadI => 3,
            Add | Dp3 | Dp4 | Dph | DphI | Dst | DstI | Mul | Sge | SgeI | Slt | SltI | Max
            | Min | Cmp => 2,
            Ex2 | Lg2 | LitP | Flr | Rcp | Rsq | Mov | Mova => 1,
            // nop, emits and the encodings that do nothing
            _ => return,
        };
        let mask = mask(op.mask);
        let effect = match op.opcode {
            Mova => op.mask & 0b1100 != 0,
            Cmp | LitP => true,
            _ => !mask.is_empty(),
        };
        if !effect {
            return;
        }
        // the sources on one line, what they make of each other on the next, the
        // braces around keep the names from reaching past the instruction
        let _ = writeln!(out, "{indent}{{");
        let mut declared = String::from("vec4 ");
        for position in 0..sources {
            let value = self.operand(&op.sources[position]);
            let _ = write!(
                declared,
                "{}{} = {value}",
                if position == 0 { "" } else { ", " },
                ["a", "b", "c"][position]
            );
        }
        let _ = writeln!(out, "{indent}    {declared};");
        let destination = register(op.destination);
        // the whole register when the mask leaves nothing out, the masked
        // components at once otherwise, the others keeping their values, and
        // nothing at all when the mask is empty, the condition the only effect
        let masked = |out: &mut String, expr: &str| {
            if mask.is_empty() {
                return;
            }
            if mask.len() == 4 {
                let _ = writeln!(out, "{indent}    {destination} = {expr};");
            } else {
                let _ = writeln!(out, "{indent}    vec4 result = {expr};");
                let _ = writeln!(out, "{indent}    {destination}.{mask} = result.{mask};");
            }
        };
        match op.opcode {
            Add => masked(out, "a + b"),
            Dp3 => masked(out, "vec4(dot3(a, b))"),
            Dp4 => masked(out, "vec4(dot4(a, b))"),
            // the first source's w taken as one
            Dph | DphI => masked(out, "vec4(dot3(a, b) + b.w)"),
            Dst | DstI => masked(out, "vec4(1.0, multiply(a.y, b.y), a.z, b.w)"),
            Ex2 => masked(out, "vec4(exp2(a.x))"),
            Lg2 => masked(out, "vec4(log2(a.x))"),
            LitP => {
                let _ = writeln!(out, "{indent}    condition = bvec2(a.x >= 0.0, a.w >= 0.0);");
                masked(out, "vec4(max(a.x, 0.0), clamp(a.y, -127.9961, 127.9961), 0.0, max(a.w, 0.0))")
            }
            Mul => masked(out, "multiply4(a, b)"),
            Sge | SgeI => masked(out, "vec4(greaterThanEqual(a, b))"),
            Slt | SltI => masked(out, "vec4(lessThan(a, b))"),
            Flr => masked(out, "floor(a)"),
            // NaN acting like on hardware, max(0, NaN) is NaN but max(NaN, 0) is 0
            Max => masked(
                out,
                "vec4(a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w)",
            ),
            Min => masked(
                out,
                "vec4(a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w)",
            ),
            Rcp => masked(out, "vec4(1.0 / a.x)"),
            Rsq => masked(out, "vec4(1.0 / sqrt(a.x))"),
            Mov => masked(out, "a"),
            Mad | MadI => masked(out, "multiply4(a, b) + c"),
            Mova => {
                if op.mask & 0b1000 != 0 {
                    let _ = writeln!(out, "{indent}    address.x = to_int(a.x);");
                }
                if op.mask & 0b0100 != 0 {
                    let _ = writeln!(out, "{indent}    address.y = to_int(a.y);");
                }
            }
            Cmp => {
                let [x, y] = op.instruction.compare_modes();
                let (x, y) = (compare(x, "a.x", "b.x"), compare(y, "a.y", "b.y"));
                let _ = writeln!(out, "{indent}    condition = bvec2({x}, {y});");
            }
            _ => unreachable!("every opcode with sources has a result"),
        }
        let _ = writeln!(out, "{indent}}}");
    }

    /// a bool flow instruction's condition worked out from the folded bools, none
    /// when the conditions stay runtime reads of the bools uniform
    fn folded(&self, op: &Op) -> Option<bool> {
        folded(op, self.spec)
    }

    /// is a flow instruction taken, like shade.vert's flow_condition works it out,
    /// its fields folded in, a bool instruction's condition a constant when the
    /// translation got the bools to fold it w/
    fn taken(&self, op: &Op) -> String {
        if let Some(taken) = self.folded(op) {
            return taken.to_string();
        }
        let instruction = op.instruction;
        let set = format!("((bools & {}u) != 0u)", 1u32 << instruction.bool_index());
        match op.opcode {
            OpCode::Call | OpCode::Break => "true".to_owned(),
            OpCode::CallU | OpCode::IfU => set,
            // the low bit of its count flips it
            OpCode::JmpU if instruction.0 & 1 == 0 => set,
            OpCode::JmpU => format!("!{set}"),
            _ => {
                let [x, y] = instruction.condition_reference();
                let x = if x { "condition.x" } else { "!condition.x" };
                let y = if y { "condition.y" } else { "!condition.y" };
                match instruction.condition_op() {
                    0 => format!("({x} || {y})"),
                    1 => format!("({x} && {y})"),
                    2 => x.to_owned(),
                    _ => y.to_owned(),
                }
            }
        }
    }

    /// a source's value w/ its swizzle and negation, like shade.vert's source and operand read it
    fn operand(&self, operand: &Operand) -> String {
        let register = operand.register;
        let value = if register < 0x10 {
            if self.packed & (1 << register) == 0 {
                // nothing packed for it, shade.vert reads zero
                "vec4(0.0)".to_owned()
            } else {
                format!("v{register}")
            }
        } else if register < 0x20 {
            format!("t{}", register - 0x10)
        } else {
            let uniform = register - 0x20;
            match operand.index {
                0 => format!("floats[{uniform}]"),
                index => format!(
                    "uniform_at({uniform} + address.{})",
                    ["x", "y", "z"][(index as usize - 1).min(2)]
                ),
            }
        };
        let swizzled = if operand.swizzle == [0, 1, 2, 3] {
            value
        } else {
            let swizzle: String = operand
                .swizzle
                .iter()
                .map(|&component| b"xyzw"[component as usize & 3] as char)
                .collect();
            format!("{value}.{swizzle}")
        };
        if operand.negate {
            format!("-{swizzled}")
        } else {
            swizzled
        }
    }
}

/// what pushed a block the structured walk keeps: a loop, which a break can end;
/// a call, under which a subroutine's own blocks sit; an if, for the rest
#[derive(Clone, Copy, PartialEq)]
enum BlockKind {
    Call,
    If,
    Loop,
}

#[derive(Clone, Copy)]
struct OpenBlock {
    kind: BlockKind,
}

/// how a region's walk ended
#[derive(Clone, Copy, PartialEq)]
enum Halt {
    /// execution reached the region's end addr, whoever emitted the region takes it from there
    Boundary,
    /// an end instruction stopped the program, the code holds the return for it
    Finished,
    /// a break left the loop this region sits in
    Broke,
}

/// what a flow instruction inside a region leaves the walk w/
enum FlowHalt {
    /// the walk goes on from this addr
    Continue(u32),
    /// the region is done, its caller takes the halt
    Halt(Halt),
}

/// the translation of a program's flow into structured GLSL: real ifs, loops and
/// calls instead of the interpreter's switch over addresses, which a slow driver
/// compiles times over slower than straight code. The walk follows execution the
/// way the interpreter does, an addr at a time w/ the blocks open there, and any
/// program whose flow does not fit a tree — a jump into the middle of a loop or
/// an if, a jump back, a subroutine that calls itself, an end inside a call, a
/// stack the interpreter would drop blocks off — is refused, leaving that program
/// to the machine. Where it does fit, the code runs exactly like the interpreter:
/// the calls return where the interpreter's blocks return, the loops round and
/// step the addr register like its loop blocks do, a break leaves the innermost
/// loop, and the budget is counted per run like the machine counts it
struct Structured<'a> {
    translator: &'a Translator<'a>,
    /// the subroutine bodies emitted, by the range their calls name
    functions: Vec<((u32, u32), String)>,
    /// the subroutines whose runs can cross the budget, whose call sites check done
    guards: HashSet<(u32, u32)>,
    /// the subroutine being emitted, whose runs the budget guards belong to
    current: Option<(u32, u32)>,
    /// the subroutines being emitted, a call into one of these is recursion
    active: HashSet<(u32, u32)>,
    /// the addrs already in the code, a second visit means the flow does not fit a tree
    emitted: HashSet<u32>,
}

impl<'a> Structured<'a> {
    fn new(translator: &'a Translator<'a>) -> Self {
        Structured {
            translator,
            functions: Vec::new(),
            guards: HashSet::new(),
            current: None,
            active: HashSet::new(),
            emitted: HashSet::new(),
        }
    }

    /// the subroutine bodies and run()'s body, or why the program stays on the machine
    fn emit(mut self) -> Result<(String, String, bool), String> {
        let mut body = String::new();
        // the blocks start empty like shade.vert's do, the walk from the entry
        self.region(
            self.translator.entry,
            PROGRAM_SIZE as u32,
            &mut Vec::new(),
            0,
            false,
            &mut body,
        )?;
        let mut functions = String::new();
        for ((destination, count), _) in &self.functions {
            let _ = writeln!(functions, "void fn_{destination}_{count}();");
        }
        if !self.functions.is_empty() {
            functions.push('\n');
        }
        for ((destination, count), code) in &self.functions {
            let _ = writeln!(functions, "void fn_{destination}_{count}() {{");
            functions.push_str(code);
            let _ = writeln!(functions, "}}\n");
        }
        Ok((functions, body, !self.guards.is_empty()))
    }

    /// a subroutine's body, emitted once per range its calls name
    fn subroutine(
        &mut self,
        (destination, count): (u32, u32),
        base_depth: usize,
    ) -> Result<(), String> {
        self.active.insert((destination, count));
        let mut code = String::new();
        let mut open = vec![OpenBlock {
            kind: BlockKind::Call,
        }];
        let previous = self.current.replace((destination, count));
        let halt = self.region(
            destination,
            destination + count,
            &mut open,
            base_depth,
            true,
            &mut code,
        );
        self.current = previous;
        self.active.remove(&(destination, count));
        let halt = halt?;
        if halt != Halt::Boundary {
            // an end stops the whole program and a break out of a loop the call's
            // caller holds is control a call cannot carry, the machine runs those
            return Err("a subroutine the program stops inside or breaks out of".to_owned());
        }
        self.functions.push(((destination, count), code));
        Ok(())
    }

    /// the code from `at` while execution stays in the region, which ends at `boundary`:
    /// falling there hands the walk back to whoever emitted the region, the if's join,
    /// the loop's round, the call's return, like the interpreter's block ending there.
    /// `open` holds the kinds of the blocks open and `depth` how many, as shade.vert
    /// counts them — a subroutine's own stack starts at one, on top of the caller's depth
    fn region(
        &mut self,
        at: u32,
        boundary: u32,
        open: &mut Vec<OpenBlock>,
        depth: usize,
        in_function: bool,
        out: &mut String,
    ) -> Result<Halt, String> {
        let mut at = at;
        loop {
            if at >= boundary {
                return Ok(Halt::Boundary);
            }
            if !self.emitted.insert(at) {
                return Err(format!(
                    "the flow reaches {at} twice, which no tree carries"
                ));
            }
            let run = self
                .translator
                .runs
                .get(&at)
                .ok_or_else(|| format!("the run at {at} never comes reachable"))?;
            let (length, body, exit) = (run.length(), run.body.clone(), run.exit);
            // the budget like the machine counts it, the calls' runs inside their functions too
            let _ = writeln!(out, "    budget += {length}u;");
            for (i, address) in (0u32..).zip(body.iter().copied()) {
                let op = &self.translator.ops[address as usize];
                if i > 0 && op.opcode.writes() && op.destination < 0x10 {
                    let stop = if in_function {
                        "done = true; return;"
                    } else {
                        "return;"
                    };
                    if in_function {
                        if let Some(key) = self.current {
                            self.guards.insert(key);
                        }
                    }
                    let _ = writeln!(
                        out,
                        "    if (budget >= {}u) {{ {stop} }}",
                        BUDGET + length - i
                    );
                }
                self.translator.instruction(out, address, "    ");
            }
            match exit {
                Exit::Fall(next) => at = next,
                Exit::End => {
                    if in_function {
                        return Err("an end inside a subroutine stops the whole program".to_owned());
                    }
                    let _ = writeln!(out, "    return;");
                    return Ok(Halt::Finished);
                }
                Exit::Flow(flow_at) => {
                    match self.flow(flow_at, boundary, open, depth, in_function, out)? {
                        FlowHalt::Continue(next) => at = next,
                        FlowHalt::Halt(halt) => return Ok(halt),
                    }
                }
            }
        }
    }

    /// a flow instruction inside the region, what it puts in the code and where the walk goes on
    fn flow(
        &mut self,
        at: u32,
        boundary: u32,
        open: &mut Vec<OpenBlock>,
        depth: usize,
        in_function: bool,
        out: &mut String,
    ) -> Result<FlowHalt, String> {
        use OpCode::*;
        let op = &self.translator.ops[at as usize];
        let (destination, count) = op.instruction.flow_target();
        let next = at + 1;
        match op.opcode {
            Call | CallC | CallU => {
                if count == 0 {
                    // the block ends where it starts, the interpreter pops it at once and both ways go on
                    return Ok(FlowHalt::Continue(next));
                }
                // a bool call the folded bools decide not to make, the code goes on past it
                if matches!(op.opcode, CallU) && self.translator.folded(op) == Some(false) {
                    return Ok(FlowHalt::Continue(next));
                }
                if depth >= BLOCK_LIMIT {
                    return Err(
                        "a call where the interpreter's stack is full and drops it".to_owned()
                    );
                }
                let key = (destination, count);
                if self.active.contains(&key) {
                    return Err("a subroutine that calls itself".to_owned());
                }
                if self.functions.iter().all(|(known, _)| *known != key) {
                    self.subroutine(key, depth + 1)?;
                }
                let guarded = self.guards.contains(&key);
                let taken_ = self.translator.taken(op);
                // a plain call, or a bool one the folded bools make: the call happens, no condition to check
                let unconditional = matches!(op.opcode, Call)
                    || (matches!(op.opcode, CallU) && self.translator.folded(op) == Some(true));
                if unconditional {
                    let _ = writeln!(out, "    fn_{destination}_{count}();");
                    if guarded {
                        let _ = writeln!(out, "    if (done) {{ return; }}");
                    }
                } else {
                    let _ = writeln!(out, "    if ({taken_}) {{");
                    let _ = writeln!(out, "        fn_{destination}_{count}();");
                    if guarded {
                        let _ = writeln!(out, "        if (done) {{ return; }}");
                    }
                    let _ = writeln!(out, "    }}");
                }
                Ok(FlowHalt::Continue(next))
            }
            IfU | IfC => {
                if destination < next {
                    return Err("an if whose body ends b4 it starts".to_owned());
                }
                if depth >= BLOCK_LIMIT {
                    return Err(
                        "an if where the interpreter's stack is full and drops it".to_owned()
                    );
                }
                let after = destination + count;
                let taken_ = self.translator.taken(op);
                // a bool if the folded bools decide runs one block of its own, the
                // other never, w/ no condition to check
                let folded = if matches!(op.opcode, IfU) { self.translator.folded(op) } else { None };
                match folded {
                    Some(true) => {
                        let mut then_open = open.clone();
                        then_open.push(OpenBlock {
                            kind: BlockKind::If,
                        });
                        let halt = self.region(
                            next,
                            destination,
                            &mut then_open,
                            depth + 1,
                            in_function,
                            out,
                        )?;
                        return Ok(match halt {
                            Halt::Finished => FlowHalt::Halt(Halt::Finished),
                            _ => FlowHalt::Continue(after),
                        });
                    }
                    Some(false) => {
                        if count > 0 {
                            let mut else_open = open.clone();
                            else_open.push(OpenBlock {
                                kind: BlockKind::If,
                            });
                            let halt = self.region(
                                destination,
                                after,
                                &mut else_open,
                                depth + 1,
                                in_function,
                                out,
                            )?;
                            return Ok(match halt {
                                Halt::Finished => FlowHalt::Halt(Halt::Finished),
                                _ => FlowHalt::Continue(after),
                            });
                        }
                        // no else of its own, nothing of the if runs at all
                        return Ok(FlowHalt::Continue(after));
                    }
                    None => {}
                }
                let _ = writeln!(out, "    if ({taken_}) {{");
                let mut then_open = open.clone();
                then_open.push(OpenBlock {
                    kind: BlockKind::If,
                });
                let then = self.region(
                    next,
                    destination,
                    &mut then_open,
                    depth + 1,
                    in_function,
                    out,
                )?;
                let _ = writeln!(out, "    }}");
                let otherwise = if count > 0 {
                    let _ = writeln!(out, "    else {{");
                    let mut else_open = open.clone();
                    else_open.push(OpenBlock {
                        kind: BlockKind::If,
                    });
                    let halt = self.region(
                        destination,
                        after,
                        &mut else_open,
                        depth + 1,
                        in_function,
                        out,
                    )?;
                    let _ = writeln!(out, "    }}");
                    halt
                } else {
                    // no else of its own, the interpreter walks the body's end to the join
                    Halt::Boundary
                };
                Ok(match (then, otherwise) {
                    (Halt::Finished, Halt::Finished) => FlowHalt::Halt(Halt::Finished),
                    _ => FlowHalt::Continue(after),
                })
            }
            JmpC | JmpU => {
                if destination == next {
                    return Ok(FlowHalt::Continue(next));
                }
                let folded = if matches!(op.opcode, JmpU) { self.translator.folded(op) } else { None };
                if destination >= PROGRAM_SIZE as u32 {
                    // past the program the interpreter gives up, and so does everything
                    if in_function {
                        return Err("a jump from a subroutine past the program".to_owned());
                    }
                    match folded {
                        Some(false) => return Ok(FlowHalt::Continue(next)),
                        Some(true) => {
                            let _ = writeln!(out, "    return;");
                            return Ok(FlowHalt::Halt(Halt::Finished));
                        }
                        None => {}
                    }
                    let taken_ = self.translator.taken(op);
                    return Ok(match op.opcode {
                        JmpU => {
                            let _ = writeln!(out, "    return;");
                            FlowHalt::Halt(Halt::Finished)
                        }
                        _ => {
                            let _ = writeln!(out, "    if ({taken_}) {{ return; }}");
                            FlowHalt::Continue(next)
                        }
                    });
                }
                if destination <= at {
                    return Err(format!(
                        "a jump back to {destination}, which only the machine carries"
                    ));
                }
                if destination > boundary {
                    return Err(format!(
                        "a jump to {destination}, past this region's end at {boundary}"
                    ));
                }
                match folded {
                    // the jump is all this does: nothing runs where it skips, the walk lands where it jumps
                    Some(true) => Ok(FlowHalt::Continue(destination)),
                    // the jump never happens, the walk goes on past it
                    Some(false) => Ok(FlowHalt::Continue(next)),
                    None => {
                        // the run between here and where it jumps is this jump's alone, walled
                        // off, the code it skips only its other way reaches
                        let taken_ = self.translator.taken(op);
                        let skipped = format!("!{taken_}");
                        let _ = writeln!(out, "    if ({skipped}) {{");
                        self.region(next, destination, open, depth, in_function, out)?;
                        let _ = writeln!(out, "    }}");
                        // a break inside left the loop around this region, the jump's own way goes on
                        Ok(FlowHalt::Continue(destination))
                    }
                }
            }
            Loop => {
                if depth >= BLOCK_LIMIT {
                    return Err(
                        "a loop where the interpreter's stack is full and drops it".to_owned()
                    );
                }
                let integer = op.instruction.integer_index();
                let end = destination + 1;
                let _ = writeln!(out, "    {{");
                let rounds = self.translator.spec.map(|spec| spec.integers[integer as usize]);
                let halt = match rounds {
                    Some([count, start, step]) => {
                        // the loop's own rounds, start and step folded in, no integer register read
                        let _ = writeln!(out, "        address.z = {};", start as i32);
                        let _ = writeln!(out, "        for (uint it = 0u; it <= {count}u; it++) {{");
                        open.push(OpenBlock {
                            kind: BlockKind::Loop,
                        });
                        let halt = self.region(next, end, open, depth + 1, in_function, out);
                        open.pop();
                        let halt = halt?;
                        // the interpreter adds to the loop's addr register when the run reaches
                        // the loop's end, every round and the last one, and a break skips it
                        let _ = writeln!(out, "            address.z += {};", step as i8 as i32);
                        halt
                    }
                    _ => {
                        let _ = writeln!(out, "        ivec4 integer = integers[{integer}];");
                        let _ = writeln!(out, "        address.z = integer.y;");
                        let _ = writeln!(
                            out,
                            "        for (uint it = 0u; it <= uint(integer.x); it++) {{"
                        );
                        open.push(OpenBlock {
                            kind: BlockKind::Loop,
                        });
                        let halt = self.region(next, end, open, depth + 1, in_function, out);
                        open.pop();
                        let halt = halt?;
                        // the interpreter adds to the loop's addr register when the run reaches
                        // the loop's end, every round and the last one, and a break skips it
                        let _ = writeln!(out, "            address.z += integer.z;");
                        halt
                    }
                };
                let _ = writeln!(out, "        }}");
                let _ = writeln!(out, "    }}");
                Ok(match halt {
                    Halt::Finished => FlowHalt::Halt(Halt::Finished),
                    _ => FlowHalt::Continue(end),
                })
            }
            Break | BreakC => {
                // a break ends the innermost loop the region itself sits in, the
                // interpreter popping everything up to it; one past a subroutine's
                // own blocks is control a call cannot carry
                let own = open.split_at(if in_function { 1 } else { 0 }).1;
                match own.iter().rposition(|block| block.kind == BlockKind::Loop) {
                    None if in_function => {
                        Err("a break out of a loop the subroutine is not in".to_owned())
                    }
                    None => Ok(FlowHalt::Continue(next)),
                    Some(_) => Ok(match op.opcode {
                        Break => {
                            let _ = writeln!(out, "    break;");
                            FlowHalt::Halt(Halt::Broke)
                        }
                        _ => {
                            let _ = writeln!(out, "    if ({}) {{ break; }}", self.translator.taken(op));
                            FlowHalt::Continue(next)
                        }
                    }),
                }
            }
            _ => unreachable!("only flow instructions end a run with flow"),
        }
    }
}

/// every addr execution can come in at, the entry and whatever the flow instructions at some addrs can send it to,
/// a block's end included, so runs split there
fn starts(ops: &[Op], entry: u32, flows: impl IntoIterator<Item = u32>) -> BTreeSet<u32> {
    let mut starts = BTreeSet::from([entry]);
    for at in flows {
        let op = &ops[at as usize];
        let (destination, count) = op.instruction.flow_target();
        let next = at + 1;
        match op.opcode {
            OpCode::Call | OpCode::CallC | OpCode::CallU => starts.extend([destination, destination + count, next]),
            // the body's end is the destination, or the body's start when the destination comes first
            OpCode::IfU | OpCode::IfC => starts.extend([next, destination, destination + count]),
            OpCode::JmpC | OpCode::JmpU => starts.extend([destination, next]),
            OpCode::Loop => starts.extend([next, destination + 1]),
            OpCode::Break | OpCode::BreakC | OpCode::End => {
                starts.insert(next);
            }
            _ => {}
        }
    }
    starts
}

/// the run from start, up to the next start, an end or a flow instruction
fn scan(ops: &[Op], starts: &BTreeSet<u32>, start: u32) -> Run {
    let mut body = Vec::new();
    let mut at = start;
    let exit = loop {
        if at as usize >= PROGRAM_SIZE || (at != start && starts.contains(&at)) {
            break Exit::Fall(at);
        }
        match ops[at as usize].opcode {
            OpCode::End => break Exit::End,
            OpCode::Call
            | OpCode::CallC
            | OpCode::CallU
            | OpCode::IfU
            | OpCode::IfC
            | OpCode::JmpC
            | OpCode::JmpU
            | OpCode::Loop
            | OpCode::Break
            | OpCode::BreakC => break Exit::Flow(at),
            _ => body.push(at),
        }
        at += 1;
    };
    Run { body, exit }
}

/// a block open on the stack as the translation follows execution,
/// all of it except how many more times a loop goes round, the uniforms decide that
#[derive(Clone, PartialEq, Eq, Hash)]
struct Open {
    end: u32,
    /// where execution goes once the block is done
    back: u32,
    /// where a loop goes round again from
    start: u32,
    is_loop: bool,
}

/// the runs execution can reach from the entry, following it w/ the blocks it has open like shade.vert does,
/// every way a condition or a loop's count could send it
/// a block's end is only an end w/ the block open, so the code a subroutine runs into at its end doesn't run
fn reachable(ops: &[Op], starts: &BTreeSet<u32>, entry: u32, spec: Option<Specialization>) -> Result<BTreeMap<u32, Run>, String> {
    let mut runs = BTreeMap::new();
    let mut seen = HashSet::new();
    let mut pending = vec![(entry, Vec::new())];
    while let Some((at, open)) = pending.pop() {
        for (at, open) in settle(at, open) {
            if at as usize >= PROGRAM_SIZE || !seen.insert((at, open.clone())) {
                continue;
            }
            if seen.len() > STATES {
                return Err(format!("its flow goes more than {STATES} ways"));
            }
            let exit = runs.entry(at).or_insert_with(|| scan(ops, starts, at)).exit;
            match exit {
                Exit::Fall(next) => pending.push((next, open)),
                Exit::End => {}
                Exit::Flow(flow) => pending.extend(follow(&ops[flow as usize], flow, open, spec)),
            }
        }
    }
    Ok(runs)
}

/// where execution goes once the blocks ending where it is are done, innermost first,
/// like the top of the dispatch loop works it out, a loop going round again or not
fn settle(at: u32, open: Vec<Open>) -> Vec<(u32, Vec<Open>)> {
    let mut settled = Vec::new();
    let mut seen = HashSet::new();
    let mut pending = vec![(at, open)];
    while let Some((at, mut open)) = pending.pop() {
        if !seen.insert((at, open.clone())) {
            continue;
        }
        match open.last().cloned() {
            Some(top) if top.end == at => {
                if top.is_loop {
                    pending.push((top.start, open.clone()));
                }
                open.pop();
                pending.push((top.back, open));
            }
            _ => settled.push((at, open)),
        }
    }
    settled
}

/// where a flow instruction can send execution and the blocks it leaves open, both ways where
/// its condition decides, the one way a folded bool instruction decides on
fn follow(op: &Op, at: u32, open: Vec<Open>, spec: Option<Specialization>) -> Vec<(u32, Vec<Open>)> {
    let (destination, count) = op.instruction.flow_target();
    let next = at + 1;
    let push = |mut open: Vec<Open>, block: Open| {
        if open.len() < BLOCK_LIMIT {
            open.push(block);
        }
        open
    };
    let call = Open { end: destination + count, back: next, start: destination, is_loop: false };
    match op.opcode {
        OpCode::Call => vec![(destination, push(open, call))],
        OpCode::CallC => vec![(destination, push(open.clone(), call)), (next, open)],
        OpCode::CallU => match folded(op, spec) {
            Some(false) => vec![(next, open)],
            Some(true) => vec![(destination, push(open, call))],
            None => vec![(destination, push(open.clone(), call)), (next, open)],
        },
        OpCode::IfU | OpCode::IfC => {
            let after = destination + count;
            let body = Open { end: next + (destination - next.min(destination)), back: after, start: next, is_loop: false };
            let otherwise = Open { end: after, back: after, start: destination, is_loop: false };
            if op.opcode == OpCode::IfU {
                match folded(op, spec) {
                    Some(true) => return vec![(next, push(open, body))],
                    Some(false) => return vec![(destination, push(open, otherwise))],
                    None => {}
                }
            }
            vec![(next, push(open.clone(), body)), (destination, push(open, otherwise))]
        }
        OpCode::JmpC => vec![(destination, open.clone()), (next, open)],
        OpCode::JmpU => match folded(op, spec) {
            Some(true) => vec![(destination, open)],
            Some(false) => vec![(next, open)],
            None => vec![(destination, open.clone()), (next, open)],
        },
        OpCode::Loop => {
            let block = Open { end: destination + 1, back: destination + 1, start: next, is_loop: true };
            vec![(next, push(open, block))]
        }
        OpCode::Break => vec![broken(open, next)],
        OpCode::BreakC => vec![broken(open.clone(), next), (next, open)],
        _ => Vec::new(),
    }
}

/// a break, out of the innermost loop and whatever's open inside it, or on w/ nothing open when no loop is
fn broken(mut open: Vec<Open>, next: u32) -> (u32, Vec<Open>) {
    while let Some(block) = open.pop() {
        if block.is_loop {
            return (block.back, open);
        }
    }
    (next, open)
}

/// a bool flow instruction's condition worked out from the folded bools, none
/// when the conditions stay runtime reads of the bools uniform
fn folded(op: &Op, spec: Option<Specialization>) -> Option<bool> {
    let spec = spec?;
    let set = spec.bools & (1 << op.instruction.bool_index()) != 0;
    match op.opcode {
        OpCode::CallU | OpCode::IfU => Some(set),
        // the low bit of a bool jump's count flips it
        OpCode::JmpU => Some(set == (op.instruction.flow_target().1 & 1 == 0)),
        _ => None,
    }
}

/// a comparison like shade.vert's compare makes it
/// not equal is true for NaN there, only negating equal keeps that whatever the compiler does
fn compare(mode: u32, a: &str, b: &str) -> String {
    match mode {
        0 => format!("{a} == {b}"),
        1 => format!("!({a} == {b})"),
        2 => format!("{a} < {b}"),
        3 => format!("{a} <= {b}"),
        4 => format!("{a} > {b}"),
        5 => format!("{a} >= {b}"),
        _ => "true".to_owned(),
    }
}

/// the components a write mask picks, its most significant bit x
fn mask(mask: u32) -> String {
    [(8, 'x'), (4, 'y'), (2, 'z'), (1, 'w')]
        .iter()
        .filter(|&&(bit, _)| mask & bit != 0)
        .map(|&(_, component)| component)
        .collect()
}

/// an output or temporary register a destination names, the scalars the code keeps its values in
fn register(destination: u32) -> String {
    if destination < 0x10 {
        format!("o{destination}")
    } else {
        format!("t{}", destination - 0x10)
    }
}

/// a semantic component's value like shade.vert's semantic reads it, the default for one no register carries,
/// zero for one past the enabled registers
fn semantic(slot: u32, missing: &str) -> String {
    if slot == u32::MAX {
        missing.to_owned()
    } else if slot >= 64 {
        "0.0".to_owned()
    } else {
        format!("o{}.{}", slot >> 2, ['x', 'y', 'z', 'w'][(slot & 3) as usize])
    }
}

/// the output registers the semantics' slots name, one bit each, the ones the
/// epilogue reads, which the scalars stand ready w/ their first values for
fn semantic_registers(semantics: &[u32; SEMANTICS]) -> u16 {
    semantics
        .iter()
        .fold(0u16, |mask, &slot| if slot < 64 { mask | 1 << (slot >> 2) } else { mask })
}

/// the scalar registers the code keeps its values in, in place of the arrays: names
/// nothing can alias, where temps[3] and outputs[3] read like they might overlap
fn scalar_registers(temps: u16, outputs: u16) -> String {
    let names = |prefix: char, mask: u16| {
        (0..16)
            .filter(|register| mask & (1 << register) != 0)
            .map(|register| format!("{prefix}{register}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut out = String::new();
    for (prefix, mask) in [('t', temps), ('o', outputs)] {
        let list = names(prefix, mask);
        if !list.is_empty() {
            let _ = writeln!(out, "vec4 {list};");
        }
    }
    out.push('\n');
    out
}

/// main()'s first values for the scalar registers, the temps like the unit starts them
/// (a title counts on an unwritten temp's w of one), the outputs zero
fn scalar_inits(temps: u16, outputs: u16) -> String {
    let mut out = String::new();
    for register in (0..16).filter(|register| temps & (1 << register) != 0) {
        let _ = writeln!(out, "    t{register} = vec4(0.0, 0.0, 0.0, 1.0);");
    }
    for register in (0..16).filter(|register| outputs & (1 << register) != 0) {
        let _ = writeln!(out, "    o{register} = vec4(0.0);");
    }
    out
}

/// the outputs shade.vert's main writes, one semantic slot a varying
#[cfg(feature = "vulkan")]
const OUT: &str = r#"layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_texcoords01;
layout(location = 2) out vec2 out_texcoord2;
layout(location = 3) noperspective out float out_depth;
layout(location = 4) out vec4 out_quaternion;
layout(location = 5) out vec4 out_view;
"#;

/// the outputs the OpenGL uber fragment stage reads, by the names it reads
/// them, declared like the pass-through vertex stage declares them: no
/// explicit locations, the fragment's ins matching by name alone, since a
/// location on the vertex side alone reads to Intel's GL linker as a
/// disagreement over every varying ("Type mismatch", then "Out of resource
/// error"), where the same pair of stages w/o locations links
const OUT_GL: &str = r#"out vec4 vertex_color;
noperspective out float pica_depth;
noperspective out float pica_inverse_w;
out vec2 uv0;
out vec2 uv1;
out vec2 uv2;
out float q0;
out vec4 quaternion;
out vec3 view;
"#;

/// what the Vulkan vertex stage reads besides its program, the same layouts so
/// the shading stage fills it the same way, and no program buffer
#[cfg(feature = "vulkan")]
const SHADING_BLOCK: &str = r#"layout(std430, {SET}binding = 6) readonly buffer Shading {
    vec4 floats[96];
    ivec4 integers[4];
    uint bools;
    uint entry;
    uint pad[2];
    uint semantics[24];
    vec4 depth_map;
    vec4 viewport;
    uvec4 attributes[16];
    vec4 defaults[16];
};

layout(std430, {SET}binding = 7) readonly buffer Inputs {
    uint vertex_bytes[];
};
"#;

/// what the OpenGL vertex stage reads besides its program, plain uniforms:
/// a storage buffer in the vertex stage is what Intel's Gen8 GL driver never
/// finishes with — its compiler spins forever on the first program that reads
/// one — so the GL stage takes the paths every driver has had forever, the
/// uniform arrays the words fill in the order the block lays them out, and the
/// words of the input registers riding a texture whose rows are 1024 four-word
/// texels wide, 4096 words a row. The bools and the integer ones are not here:
/// the translation folds the draw's own values into the branches and the loops,
/// so no shader of its reads them
const SHADING_UNIFORMS_GL: &str = r#"uniform vec4 floats[96];
uniform uint semantics[24];
uniform vec4 depth_map;
uniform vec4 viewport;
uniform uvec4 attributes[16];
uniform vec4 defaults[16];

uniform highp usampler2D pica_inputs;
"#;

/// how one word of the input registers' bytes comes out on Vulkan, straight
/// from the storage block
#[cfg(feature = "vulkan")]
const INPUT_WORD_VULKAN: &str = r#"uint input_word(uint index) {
    return vertex_bytes[index];
}

"#;

/// how one word of the input registers' bytes comes out on OpenGL, out of the
/// unsigned integer texture, one fetch a word whether it sits in a row's last
/// texel or not
const INPUT_WORD_GL: &str = r#"uint input_word(uint index) {
    uint within = index & 4095u;
    return texelFetch(pica_inputs, ivec2(int(within >> 2u), int(index >> 12u)), 0)[int(within & 3u)];
}

"#;

/// the interpreter state and the helpers its math uses, the same layouts so the
/// shading stage fills them the same way. The temporary and output registers are
/// not here: the translation stands a scalar of their own in for each one the
/// program touches, names nothing can alias, which a driver's alias analysis
/// sees thru and a slow one compiles fast
const HELPERS_STATE: &str = r#"ivec3 address;
bvec2 condition;

float multiply(float a, float b) {
    float product = a * b;
    return isnan(product) && !isnan(a) && !isnan(b) ? 0.0 : product;
}

int to_int(float value) {
    return isnan(value) ? 0 : int(clamp(value, -2147483648.0, 2147483520.0));
}

vec4 multiply4(vec4 a, vec4 b) {
    return vec4(multiply(a.x, b.x), multiply(a.y, b.y), multiply(a.z, b.z), multiply(a.w, b.w));
}

float dot3(vec4 a, vec4 b) {
    return multiply(a.x, b.x) + multiply(a.y, b.y) + multiply(a.z, b.z);
}

float dot4(vec4 a, vec4 b) {
    return dot3(a, b) + multiply(a.w, b.w);
}

"#;

/// a uniform read thru an addr register, kept in bounds like shade.vert reads it,
/// only in the shaders whose program reads one that way
const UNIFORM_AT: &str = r#"vec4 uniform_at(int index) {
    return index >= 0 && index < 96 ? floats[index] : vec4(0.0);
}

"#;

/// the input registers' bytes coming out as values, only in the shaders whose
/// program reads them; the vertex index is Vulkan's gl_VertexIndex or GL's
/// gl_VertexID, and a word of the bytes comes from input_word, which each flavor provides
const HELPERS_INPUT: &str = r#"uint byte_at(uint at) {
    return (input_word(at >> 2u) >> ((at & 3u) * 8u)) & 0xFFu;
}

uint word_at(uint at) {
    uint shift = (at & 3u) * 8u;
    uint low = input_word(at >> 2u);
    if (shift == 0u) {
        return low;
    }
    return (low >> shift) | (input_word((at >> 2u) + 1u) << (32u - shift));
}

float component(uint at, uint type) {
    if (type == 0u) {
        float value = float(byte_at(at));
        return value >= 128.0 ? value - 256.0 : value;
    }
    if (type == 1u) {
        return float(byte_at(at));
    }
    if (type == 2u) {
        float value = float(word_at(at) & 0xFFFFu);
        return value >= 32768.0 ? value - 65536.0 : value;
    }
    return uintBitsToFloat(word_at(at));
}

vec4 input_register(uint r) {
    uvec4 field = attributes[r];
    vec4 value = defaults[r];
    uint count = field.z >> 16u;
    if (count == 0u) {
        return value;
    }
    uint type = (field.z >> 8u) & 0xFFu;
    uint size = type == 3u ? 4u : (type == 2u ? 2u : 1u);
    uint at = field.x + uint({VERTEX_INDEX}) * field.y + (field.z & 0xFFu);
    value.x = component(at, type);
    if (count > 1u) {
        value.y = component(at + size, type);
    }
    if (count > 2u) {
        value.z = component(at + 2u * size, type);
    }
    if (count > 3u) {
        value.w = component(at + 3u * size, type);
    }
    return value;
}

"#;

/// the state main() starts the structured run() from, the budget with it
fn structured_state(done_used: bool) -> String {
    let mut out = String::new();
    out.push_str("    address = ivec3(0);\n");
    out.push_str("    condition = bvec2(false);\n");
    out.push_str("    budget = 0u;\n");
    if done_used {
        out.push_str("    done = false;\n");
    }
    out.push_str("    run();\n");
    out
}

/// shade.vert's interface and the helpers its math uses, the input decoders and
/// the bounds-checked uniform read only when the program's own reads call for them
#[cfg(feature = "vulkan")]
fn header(needs_inputs: bool, needs_uniform_at: bool) -> String {
    let mut out = format!("#version 450\n\n{OUT}\n");
    out.push_str(&SHADING_BLOCK.replace("{SET}", "set = 0, "));
    if needs_uniform_at {
        out.push_str(UNIFORM_AT);
    }
    if needs_inputs {
        out.push_str(INPUT_WORD_VULKAN);
        out.push_str(&HELPERS_INPUT.replace("{VERTEX_INDEX}", "gl_VertexIndex"));
    }
    out.push_str(HELPERS_STATE);
    out
}

/// the OpenGL rasterizer's interface and the helpers its math uses, plus the
/// uniforms that say where the PICA's viewport sits on the target and whether
/// its rows run from the top, the input decoders and the bounds-checked uniform
/// read only when the program's own reads call for them
fn header_gl(needs_inputs: bool, needs_uniform_at: bool) -> String {
    let mut out = format!(
        "#version 430 core\n\n{OUT_GL}\nuniform vec2 buffer_size;\nuniform int flip;\n\n{SHADING_UNIFORMS_GL}"
    );
    if needs_uniform_at {
        out.push_str(UNIFORM_AT);
    }
    if needs_inputs {
        out.push_str(INPUT_WORD_GL);
        out.push_str(&HELPERS_INPUT.replace("{VERTEX_INDEX}", "gl_VertexID"));
    }
    out.push_str(HELPERS_STATE);
    out
}

/// shade.vert's block stack and enter, for programs w/ flow
const BLOCKS: &str = r#"uint block_end[16];
uint block_return[16];
uint block_repeat[16];
int block_increment[16];
uint block_start[16];
bool block_loop[16];
int blocks;

uint enter(uint start, uint count, uint return_address) {
    if (blocks < 16) {
        block_end[blocks] = start + count;
        block_return[blocks] = return_address;
        block_repeat[blocks] = 0u;
        block_increment[blocks] = 0;
        block_start[blocks] = start;
        block_loop[blocks] = false;
        blocks++;
    }
    return start;
}

"#;

/// shade.vert's handling of the blocks that end where execution is, a loop going round again, anything else returning, innermost first
/// naga evaluates both sides of &&, so the stack only gets looked at once it holds something
const BLOCK_ENDS: &str = r#"        while (blocks > 0) {
            int top = blocks - 1;
            if (pc != block_end[top]) {
                break;
            }
            address.z += block_increment[top];
            if (block_repeat[top] == 0u) {
                pc = block_return[top];
                blocks--;
            } else {
                block_repeat[top]--;
                pc = block_start[top];
            }
        }
"#;

/// shade.vert's main from the position on, the PICA placing vertices on a 16th of a pixel,
/// halves to even as both round them, and clipping z to -w..0, which Vulkan has as 0..w
#[cfg(feature = "vulkan")]
const EPILOGUE: &str = r#"    if (position.w > 1e-5) {
        vec2 window = viewport.xy + (position.xy / position.w * 0.5 + 0.5) * viewport.zw;
        window = roundEven(window * 16.0) / 16.0;
        vec2 placed = ((window - viewport.xy) / viewport.zw * 2.0 - 1.0) * position.w;
        position = vec4(placed, position.z, position.w);
    }
    // z on an end of the range the PICA draws when it misses one only by
    // rounding, as clip_triangle has it
    float z_over_w = position.z / position.w;
    if (z_over_w > 0.0 && z_over_w < 1e-8) {
        position.z = 0.0;
    } else if (z_over_w < -1.0 && z_over_w > -1.00001) {
        position.z = -position.w;
    }
    gl_Position = vec4(position.xy, -position.z, position.w);
"#;

/// the OpenGL flavor's main from the position on: the same 16th-of-a-pixel
/// placement and the same z nudges, the buffer's rows flipped when it runs from
/// its top, the already placed NDC taking the whole target as its viewport, and
/// z left in the PICA's -w..0 for GL's clip and the fragment's discard to cut
/// to (no gl_ClipDistance here, Intel's GL driver refuses to link a program
/// whose vertex stage writes it)
const EPILOGUE_GL: &str = r#"    // z on an end of the range the PICA draws when it misses one only by
    // rounding, as clip_triangle has it
    float z_over_w = position.z / position.w;
    if (z_over_w > 0.0 && z_over_w < 1e-8) {
        position.z = 0.0;
    } else if (z_over_w < -1.0 && z_over_w > -1.00001) {
        position.z = -position.w;
    }
    if (position.w > 1e-5) {
        vec2 window = viewport.xy + (position.xy / position.w * 0.5 + 0.5) * viewport.zw;
        window = roundEven(window * 16.0) / 16.0;
        if (flip == 1) {
            window.y = buffer_size.y - window.y;
        }
        gl_Position = vec4((window / buffer_size * 2.0 - 1.0) * position.w, position.z, position.w);
    } else {
        gl_Position = vec4(position.xy, position.z, position.w);
    }
    // the PICA draws -w <= z <= 0, GL's own clip keeps z past -w and the
    // fragment shader discards past 0, so between them the volume is the
    // PICA's; a vertex stage writing gl_ClipDistance cannot link on Intel
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// a lil random number generator, same numbers every run
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    /// an arithmetic instruction of any kind, its registers, swizzles, masks and addr registers random
    fn arithmetic(random: &mut Random) -> u32 {
        let ops = [0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x12, 0x13];
        let (destination, index, descriptor) = (random.below(32), random.below(4), random.below(128));
        let (wide, narrow) = (random.below(0x80), random.below(0x20));
        match random.below(10) {
            0..=4 => {
                let op = ops[random.below(ops.len() as u32) as usize];
                (op << 26) | (destination << 21) | (index << 19) | (wide << 12) | (narrow << 7) | descriptor
            }
            5 => {
                let op = [0x18, 0x19, 0x1A, 0x1B][random.below(4) as usize];
                (op << 26) | (destination << 21) | (index << 19) | (narrow << 14) | (wide << 7) | descriptor
            }
            6 => (0x2E << 26) | (random.below(8) << 24) | (random.below(8) << 21) | (index << 19) | (wide << 12) | (narrow << 7) | descriptor,
            7 => {
                let (src1, src3) = (random.below(0x20), random.below(0x20));
                (0b111 << 29) | (destination << 24) | (index << 22) | (src1 << 17) | (wide << 10) | (src3 << 5) | (descriptor & 0x1F)
            }
            8 => {
                let (src1, src2) = (random.below(0x20), random.below(0x20));
                (0b110 << 29) | (destination << 24) | (index << 22) | (src1 << 17) | (src2 << 12) | (wide << 5) | (descriptor & 0x1F)
            }
            // the encodings that do nothing, and a nop
            _ => [0x10 << 26, 0x1C << 26, 0x21 << 26][random.below(3) as usize] | random.below(1 << 20),
        }
    }

    /// a flow instruction of any kind, whatever it points at
    fn flow(random: &mut Random, at: u32, length: u32) -> u32 {
        let destination = random.below(length + 1);
        let count = random.below(6);
        let condition = random.below(1 << 4) << 22;
        let target = (destination << 10) | count;
        match random.below(11) {
            0 => (0x24 << 26) | target,
            1 => (0x25 << 26) | condition | target,
            2 => (0x26 << 26) | condition | target,
            3 => (0x27 << 26) | condition | target,
            4 => (0x28 << 26) | condition | target,
            5 => (0x2C << 26) | condition | target,
            6 => (0x2D << 26) | condition | target,
            // a loop whose body is the next few instructions
            7 => (0x29 << 26) | (random.below(4) << 22) | ((at + 1 + random.below(4)) << 10),
            8 => 0x20 << 26,
            9 => (0x23 << 26) | condition,
            _ => 0x22 << 26,
        }
    }

    fn unit(program: &[u32], entry: u32, random: &mut Random) -> ShaderUnit {
        let mut unit = ShaderUnit::new();
        for (i, &word) in program.iter().enumerate() {
            unit.program[i] = word;
        }
        for descriptor in unit.descriptors.iter_mut() {
            *descriptor = random.next() & 0x7FFF_FFFF;
        }
        unit.entry_point = entry;
        unit.prepare();
        unit
    }

    /// semantics the way raster.rs makes them, some components on output registers, some missing and some past the enabled ones
    fn semantics(random: &mut Random) -> [u32; SEMANTICS] {
        std::array::from_fn(|_| match random.below(8) {
            0 => u32::MAX,
            1 => u32::MAX - 1,
            _ => random.below(64),
        })
    }

    /// translates and compiles, failing w/ the source on any error, and checks the SPIR-V w/ `spirv-val` when it's installed
    #[cfg(feature = "vulkan")]
    fn compiles(unit: &ShaderUnit, semantics: &[u32; SEMANTICS]) -> String {
        let glsl = unit.translate(semantics).unwrap();
        let words = compile(&glsl).unwrap_or_else(|error| panic!("{error}\n{glsl}"));
        static CHECKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let check = CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("zakuro-translated-{}-{check}.spv", std::process::id()));
        std::fs::write(&path, words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        if let Ok(output) = std::process::Command::new("spirv-val").arg("--target-env").arg("vulkan1.3").arg(&path).output() {
            assert!(output.status.success(), "{}\n{glsl}", String::from_utf8_lossy(&output.stderr));
        }
        let _ = std::fs::remove_file(path);
        glsl
    }

    /// without Vulkan's compiler the tests settle for the OpenGL flavor
    /// translating, whose GL the differential tests compile for real
    #[cfg(not(feature = "vulkan"))]
    fn compiles(unit: &ShaderUnit, semantics: &[u32; SEMANTICS]) -> String {
        unit.translate_gl(semantics).expect("the program translated")
    }

    /// programs of nothing but arithmetic come out straight, w/ no dispatch, and compile
    #[test]
    fn straight_programs_compile() {
        let mut random = Random(11);
        for _ in 0..150 {
            let length = 1 + random.below(40);
            let mut program: Vec<u32> = (0..length).map(|_| arithmetic(&mut random)).collect();
            program.push(0x22 << 26);
            let unit = unit(&program, 0, &mut random);
            let glsl = compiles(&unit, &semantics(&mut random));
            assert!(!glsl.contains("switch"), "{glsl}");
            // the registers the code touches are scalars of their own, not the arrays
            assert!(!glsl.contains("temps["), "{glsl}");
            assert!(!glsl.contains("outputs["), "{glsl}");
        }
    }

    /// programs w/ flow of every kind, wherever it points, compile, the weird ones too, jumps out of ifs,
    /// calls that never return, breaks w/ no loop and runs past the end of the program
    #[test]
    fn programs_with_flow_compile() {
        let mut random = Random(12);
        let mut compiled = 0;
        for _ in 0..250 {
            let length = 4 + random.below(40);
            let mut program = Vec::new();
            for at in 0..length {
                program.push(if random.below(4) == 0 { flow(&mut random, at, length) } else { arithmetic(&mut random) });
            }
            program.push(0x22 << 26);
            let entry = random.below(4);
            let unit = unit(&program, entry, &mut random);
            // falling into the words after the program leaves it to the interpreter
            let semantics = semantics(&mut random);
            let translated = {
                #[cfg(feature = "vulkan")]
                {
                    unit.translate(&semantics).is_ok()
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    unit.translate_gl(&semantics).is_ok()
                }
            };
            if translated {
                compiles(&unit, &semantics);
                compiled += 1;
            }
        }
        assert!(compiled > 150, "only {compiled} of 250 programs translated");
    }

    /// execution falling into the words after a program (they run to the end of the program memory) leaves the program to the interpreter
    #[test]
    fn programs_running_into_the_rest_of_memory_stay_interpreted() {
        let mut random = Random(14);
        // a jump past the end into words of zero, each an add
        let program = [(0x2C << 26) | (1 << 22) | (8 << 10), 0x22 << 26];
        let unit = unit(&program, 0, &mut random);
        #[cfg(feature = "vulkan")]
        let refused = unit.translate(&semantics(&mut random)).is_err();
        #[cfg(not(feature = "vulkan"))]
        let refused = unit.translate_gl(&semantics(&mut random)).is_err();
        assert!(refused);
    }

    /// a program running into the last word and past it, inside a call whose end is just past the program,
    /// returns from the call there like the interpreter does
    #[test]
    fn a_call_can_end_past_the_program() {
        let mut random = Random(13);
        let mut program = vec![0u32; PROGRAM_SIZE];
        // call 4090 for 6 instructions, the end at 4096, then end
        program[0] = (0x24 << 26) | (4090 << 10) | 6;
        program[1] = 0x22 << 26;
        for word in &mut program[4090..] {
            *word = arithmetic(&mut random) & !(0x3F << 26) | (0x13 << 26);
        }
        let unit = unit(&program, 0, &mut random);
        let glsl = compiles(&unit, &semantics(&mut random));
        // the call is a function of its own, its end the return the interpreter's block makes
        assert!(glsl.contains("void fn_4090_6()"), "{glsl}");
    }

    /// a program w/ a call, an if w/ an else, a loop, a break and a jump over one
    /// instruction comes out structured: real control flow, no machine anywhere in it,
    /// the condition registers' reads the only flow checks left, the bool and integer
    /// ones folded into the code
    #[test]
    fn structured_flow_comes_out_structured() {
        let mut random = Random(15);
        let mut program = vec![0u32; PROGRAM_SIZE];
        // a conditional call over 4 instructions
        program[0] = (0x25 << 26) | (1 << 22) | (30 << 10) | 4;
        // an if over the next 3 w/ 2 of else
        program[1] = (0x27 << 26) | (1 << 22) | (5 << 10) | 2;
        // a loop whose body runs 8..16
        program[7] = (0x29 << 26) | (15 << 10);
        // a conditional break inside it
        program[9] = (0x23 << 26) | (1 << 22);
        // a conditional jump over the one instruction past it
        program[11] = (0x2C << 26) | (1 << 22) | (13 << 10);
        program[17] = 0x22 << 26;
        for at in [2, 3, 4, 5, 6, 8, 10, 12, 13, 14, 15, 16] {
            program[at] = arithmetic(&mut random);
        }
        for word in &mut program[30..34] {
            *word = arithmetic(&mut random) & !(0x3F << 26) | (0x13 << 26);
        }
        let glsl = compiles(&unit(&program, 0, &mut random), &semantics(&mut random));
        assert!(!glsl.contains("switch"), "{glsl}");
        assert!(!glsl.contains("block_end"), "{glsl}");
        assert!(glsl.contains("void fn_30_4()"), "{glsl}");
        assert!(glsl.contains("for (uint"), "{glsl}");
        assert!(glsl.contains("break;"), "{glsl}");
        assert!(glsl.contains("if (!"), "{glsl}");
        // the registers the code touches are scalars of their own, not the arrays
        assert!(!glsl.contains("temps["), "{glsl}");
        assert!(!glsl.contains("outputs["), "{glsl}");
    }

    /// what the structured translation makes of a game-shaped program — a
    /// subroutine the main calls from several sites, ifs, a jump over one —
    /// against what the machine makes of the same program, printed for the record
    #[test]
    fn a_game_shaped_program_shrinks() {
        let mut random = Random(21);
        let mut program = vec![0u32; PROGRAM_SIZE];
        // a subroutine of 24 moves at 200, the calls share it
        for at in 200..224 {
            program[at] = arithmetic(&mut random) & !(0x3F << 26) | (0x13 << 26);
        }
        // a main of 48 instructions: every 12th a call, then a loop over five
        // instructions, the rest arithmetic
        for at in 0..48u32 {
            program[at as usize] = match at % 12 {
                0 => (0x24 << 26) | (200 << 10) | 24,
                3 => (0x29 << 26) | ((at + 5) << 10),
                _ => arithmetic(&mut random),
            };
        }
        program[48] = 0x22 << 26;
        let unit = unit(&program, 0, &mut random);
        let semantics = semantics(&mut random);
        let glsl = compiles(&unit, &semantics);
        let machine = Translator::new(&unit.prepared().expect("prepared"), 0, None)
            .expect("the program split")
            .machine_gl(&semantics);
        println!(
            "the structured program is {} lines, {} bytes; the machine's is {} lines, {} bytes",
            glsl.lines().count(),
            glsl.len(),
            machine.lines().count(),
            machine.len()
        );
        assert!(!glsl.contains("switch"), "{glsl}");
        assert!(!glsl.contains("block_end"), "{glsl}");
        assert!(glsl.contains("for (uint"), "{glsl}");
        assert!(
            glsl.len() < machine.len(),
            "the structured program did not shrink"
        );
    }

    /// the bool flow a program names folds into the code: w/ the bits set the if's body,
    /// the call and the jumped-over code's other side come out as straight code, the dead
    /// sides not at all, and w/ them clear the other way. Either way no bool uniform
    /// anywhere, the values the draw carries baked in
    #[test]
    fn bool_flow_folds_into_the_code() {
        let mut program = vec![0u32; PROGRAM_SIZE];
        let mov = |destination: u32, source: u32| (0x13 << 26) | (destination << 21) | (source << 12);
        // an if on bool 0, its body the one instruction after it, its else the two past that
        program[0] = (0x27 << 26) | (2 << 10) | 2;
        program[1] = mov(0x11, 0x21);
        program[2] = mov(0x12, 0x21);
        program[3] = mov(0x12, 0x22);
        // a call on bool 1 over the one instruction at 30
        program[4] = (0x26 << 26) | (1 << 22) | (30 << 10) | 1;
        // a jump over the one instruction past it on bool 2, taken when the bit is set
        program[5] = (0x2D << 26) | (2 << 22) | (7 << 10);
        program[6] = mov(0x14, 0x23);
        program[7] = 0x22 << 26;
        program[30] = mov(0x13, 0x22);
        let semantics = [u32::MAX; SEMANTICS];
        let glsl = |bools: u16| {
            let mut unit = ShaderUnit::new();
            const IDENTITY: u32 = 0x1B << 5 | 0x1B << 14 | 0x1B << 23;
            unit.descriptors[0] = 0xF | IDENTITY;
            unit.program.copy_from_slice(&program);
            unit.bool_uniforms = bools;
            unit.prepare();
            unit.translate_gl(&semantics).expect("the program translated")
        };
        let set = glsl(0b111);
        assert!(!set.contains("bools"), "{set}");
        assert!(set.contains("t1 = "), "{set}");
        assert!(!set.contains("t2 = "), "{set}");
        assert!(set.contains("void fn_30_1()") && set.contains("t3 = "), "{set}");
        assert!(!set.contains("t4 = "), "{set}");
        let clear = glsl(0);
        assert!(!clear.contains("bools"), "{clear}");
        assert!(!clear.contains("t1 = "), "{clear}");
        assert!(clear.contains("t2 = "), "{clear}");
        assert!(!clear.contains("fn_30_1") && !clear.contains("t3 = "), "{clear}");
        assert!(clear.contains("t4 = "), "{clear}");
    }

    /// a loop's own rounds, start and step fold in from the integer register it names,
    /// no integer uniform anywhere
    #[test]
    fn a_loop_folds_its_integer_register() {
        let mut random = Random(18);
        let mut program = vec![0u32; PROGRAM_SIZE];
        // a loop over integer 2, its body the one instruction after it
        program[0] = (0x29 << 26) | (2 << 22) | (1 << 10);
        program[1] = arithmetic(&mut random);
        program[2] = 0x22 << 26;
        let mut unit = ShaderUnit::new();
        for (i, &word) in program.iter().enumerate() {
            unit.program[i] = word;
        }
        unit.int_uniforms[2] = [5, 10, 3, 0];
        unit.prepare();
        let glsl = unit.translate_gl(&semantics(&mut random)).expect("the program translated");
        assert!(glsl.contains("for (uint it = 0u; it <= 5u; it++)"), "{glsl}");
        assert!(glsl.contains("address.z = 10;"), "{glsl}");
        assert!(glsl.contains("address.z += 3;"), "{glsl}");
        assert!(!glsl.contains("integers"), "{glsl}");
        assert!(!glsl.contains("bools"), "{glsl}");
    }
}
