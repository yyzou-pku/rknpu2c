// SPDX-License-Identifier: AGPL-3.0-only
//! Build script: parses pure CMSIS-SVD files in `../../specs/` with `svd-parser`
//! (`ValidateLevel::Strict`) and generates 100% Safe Rust `RegCmdBuf` PAC + disassembler modules.

use std::collections::HashSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use svd_parser::svd::{Device, EnumeratedValues, Field, Peripheral, RegisterInfo};
use svd_parser::{Config, ValidateLevel};

struct ArchTargetRule {
    svd_rel_path: &'static str,
    out_file: &'static str,
    /// Maps `<peripheral><name>` -> `(target_id, reg_addr_uses_offset_only)`.
    /// On F3, `GLOBAL` uses `0x0008` (offset-only) with target `0x0081`, while all other
    /// peripherals use `base_address + address_offset`.
    target_map: &'static [(&'static str, u32, bool)],
    pc_sync_target: u32,
}

const F3_TARGETS: &[(&str, u32, bool)] = &[
    ("PC", 0x0101, false),
    ("GLOBAL", 0x0081, true),
    ("CNA", 0x0201, false),
    ("NBUF_WRB", 0x0401, false),
    ("CORE", 0x0801, false),
    ("DPU", 0x1001, false),
    ("DPU_RDMA", 0x2001, false),
    ("PPU", 0x4001, false),
    ("PPU_RDMA", 0x8001, false),
];

const ARCHS: &[ArchTargetRule] = &[ArchTargetRule {
    svd_rel_path: "../../specs/rv1126b_npu.svd",
    out_file: "f3.rs",
    target_map: F3_TARGETS,
    pc_sync_target: 0x0041,
}];

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let out_dir = env::var("OUT_DIR").unwrap();

    for arch in ARCHS {
        let svd_path = Path::new(&manifest_dir).join(arch.svd_rel_path);
        println!("cargo:rerun-if-changed={}", svd_path.display());

        let xml = fs::read_to_string(&svd_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", svd_path.display()));
        let cfg = Config::default().validate_level(ValidateLevel::Strict);
        let dev = svd_parser::parse_with_config(&xml, &cfg)
            .unwrap_or_else(|e| panic!("strict SVD validation failed for {}: {e:#}", svd_path.display()));

        let code = generate_arch_module(&dev, arch);
        let dst = Path::new(&out_dir).join(arch.out_file);
        fs::write(&dst, code).unwrap_or_else(|e| panic!("failed to write {}: {e}", dst.display()));
    }
}

fn to_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    let out = out.trim_matches('_').to_string();
    match out.as_str() {
        "type" | "match" | "in" | "ref" | "mod" | "fn" | "loop" | "move" | "use" | "where" => {
            format!("r#{out}")
        }
        _ => out,
    }
}

fn to_pascal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for part in s.split(|c: char| !c.is_ascii_alphanumeric()) {
        if part.is_empty() {
            continue;
        }
        let all_upper = part.chars().all(|c| !c.is_ascii_lowercase());
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            for c in chars {
                out.push(if all_upper { c.to_ascii_lowercase() } else { c });
            }
        }
    }
    if out.is_empty() || out.chars().next().unwrap().is_ascii_digit() {
        format!("V{out}")
    } else {
        out
    }
}

fn target_for(arch: &ArchTargetRule, periph_name: &str) -> (u32, bool) {
    arch.target_map
        .iter()
        .find(|&&(n, _, _)| n == periph_name)
        .map(|&(_, tid, off_only)| (tid, off_only))
        .unwrap_or_else(|| panic!("no RegCmd target mapping for peripheral '{periph_name}'"))
}

fn mask_for_width(w: u32) -> u32 {
    if w >= 32 {
        u32::MAX
    } else {
        (1u32 << w) - 1
    }
}

fn generate_arch_module(dev: &Device, arch: &ArchTargetRule) -> String {
    let mut s = String::with_capacity(256 * 1024);

    writeln!(
        s,
        "// Auto-generated from CMSIS-SVD `{}` ({}). Do not edit manually.",
        dev.name,
        &dev.version
    )
    .unwrap();
    writeln!(s).unwrap();

    // Core RegCmd packing helper and RegCmdBuf
    writeln!(s, "/// Target ID for PC_SYNC hardware barrier commands.").unwrap();
    writeln!(s, "pub const TARGET_PC_SYNC: u32 = {:#06x};", arch.pc_sync_target).unwrap();
    for p in &dev.peripherals {
        let (tid, _) = target_for(arch, &p.name);
        writeln!(s, "pub const TARGET_{}: u32 = {:#06x};", p.name.to_ascii_uppercase(), tid).unwrap();
    }
    writeln!(s).unwrap();

    writeln!(
        s,
        r#"/// Pack a 64-bit RKNPU RegCmd word: `(target << 48) | (val << 16) | reg_addr`.
#[inline]
pub const fn pack_word(target: u32, reg_addr: u32, val: u32) -> u64 {{
    assert!(target <= 0xffff && reg_addr <= 0xffff, "RegCmd header exceeds 16 bits");
    ((target as u64) << 48) | ((val as u64) << 16) | (reg_addr as u64)
}}

/// Unpack a 64-bit RKNPU RegCmd word into `(target, reg_addr, val)`.
#[inline]
pub const fn unpack_word(word: u64) -> (u32, u32, u32) {{
    let target = ((word >> 48) & 0xffff) as u32;
    let val = ((word >> 16) & 0xffff_ffff) as u32;
    let reg_addr = (word & 0xffff) as u32;
    (target, reg_addr, val)
}}

/// Call finish to commit a complete command stream.
#[must_use = "finish the RegCmd stream to check encoding errors"]
pub struct RegCmdBuf<'a> {{
    words: &'a mut Vec<u64>,
    start: usize,
    error: Option<crate::FieldError>,
}}

impl<'a> RegCmdBuf<'a> {{
    #[inline]
    pub fn new(words: &'a mut Vec<u64>) -> Self {{
        Self {{ start: words.len(), words, error: None }}
    }}

    pub fn finish(self) -> Result<(), crate::FieldError> {{
        self.error.map_or(Ok(()), Err)
    }}

    fn write(&mut self, target: u32, addr: u32, val: Result<u32, crate::FieldError>) {{
        match val {{
            Ok(bits) => {{ if self.error.is_none() {{ self.words.push(pack_word(target, addr, bits)); }} }}
            Err(e) => {{
                self.error.get_or_insert(e);
                self.words.truncate(self.start);
            }}
        }}
    }}

    #[inline]
    pub fn push_raw(&mut self, target: u32, reg_addr: u32, val: u32) -> &mut Self {{
        let result = match (target, reg_addr) {{
            (0x10000.., _) => Err(crate::FieldError {{ field: "RegCmd.target", value: target, expected: "16-bit ID" }}),
            (_, 0x10000..) => Err(crate::FieldError {{ field: "RegCmd.address", value: reg_addr, expected: "16-bit address" }}),
"#
    ).unwrap();
    // Generic raw writes must obey the same encoded value domains.
    for p in &dev.peripherals {
        for reg in p.registers() {
            if reg.fields().any(has_domain) {
                let module = format!("{}::{}", to_snake(&p.name), to_snake(&reg.name));
                let target = p.name.to_ascii_uppercase();
                writeln!(s, "            (TARGET_{target}, {module}::ADDR) => {module}::W::from_raw(val).raw(),").unwrap();
            }
        }
    }
    writeln!(s, r#"            _ => Ok(val),
        }};
        self.write(target, reg_addr, result);
        self
    }}

    #[inline]
    pub fn pc_sync(&mut self) -> &mut Self {{
        self.push_raw(TARGET_PC_SYNC, 0x0008, 0x0000_0001)
    }}
"#
    )
    .unwrap();

    // Peripheral accessors on RegCmdBuf
    for p in &dev.peripherals {
        let p_snake = to_snake(&p.name);
        let p_pascal = to_pascal(&p.name);
        writeln!(
            s,
            "    #[inline]\n    pub fn {p_snake}(&mut self) -> {p_pascal}Handle<'_, 'a> {{\n        {p_pascal}Handle {{ buf: self }}\n    }}"
        )
        .unwrap();
    }
    writeln!(s, "}}\n").unwrap();

    // Per-peripheral modules, handles, register W/R structs, and enums
    for p in &dev.peripherals {
        emit_peripheral(&mut s, p, arch);
    }

    // Disassembler for 64-bit RegCmd words
    emit_disassembler(&mut s, dev, arch);

    s
}

fn emit_peripheral(s: &mut String, p: &Peripheral, arch: &ArchTargetRule) {
    let p_snake = to_snake(&p.name);
    let p_pascal = to_pascal(&p.name);
    let (target_id, offset_only) = target_for(arch, &p.name);
    let base = p.base_address as u32;

    if let Some(desc) = &p.description {
        writeln!(s, "/// {}", desc.replace('\n', " ")).unwrap();
    }
    writeln!(s, "pub struct {p_pascal}Handle<'b, 'a> {{").unwrap();
    writeln!(s, "    buf: &'b mut RegCmdBuf<'a>,").unwrap();
    writeln!(s, "}}\n").unwrap();

    writeln!(s, "impl<'b, 'a> {p_pascal}Handle<'b, 'a> {{").unwrap();
    writeln!(s, "    pub const TARGET_ID: u32 = {target_id:#06x};").unwrap();
    writeln!(s, "    pub const BASE_ADDR: u32 = {base:#06x};").unwrap();
    writeln!(s, "    #[inline]").unwrap();
    writeln!(s, "    pub fn raw(&mut self, reg_addr: u32, val: u32) -> &mut Self {{").unwrap();
    writeln!(s, "        self.buf.push_raw(Self::TARGET_ID, reg_addr, val);").unwrap();
    writeln!(s, "        self").unwrap();
    writeln!(s, "    }}").unwrap();

    for reg in p.registers() {
        let r_snake = to_snake(&reg.name);
        let reg_addr = if offset_only {
            reg.address_offset
        } else {
            base + reg.address_offset
        };
        let reset_val = reg.properties.reset_value.unwrap_or(0) as u32;
        writeln!(
            s,
            "    /// Write `{}.{}` (`{:#06x}`) using a typed bitfield closure.",
            p.name, reg.name, reg_addr
        )
        .unwrap();
        writeln!(s, "    #[inline]").unwrap();
        writeln!(
            s,
            "    pub fn {r_snake}(&mut self, f: impl FnOnce(&mut {p_snake}::{r_snake}::W) -> &mut {p_snake}::{r_snake}::W) -> &mut Self {{"
        )
        .unwrap();
        writeln!(s, "        let mut w = {p_snake}::{r_snake}::W::reset();").unwrap();
        writeln!(s, "        f(&mut w);").unwrap();
        writeln!(s, "        self.buf.write(Self::TARGET_ID, {reg_addr:#06x}, w.raw());").unwrap();
        writeln!(s, "        self").unwrap();
        writeln!(s, "    }}").unwrap();

        writeln!(
            s,
            "    /// Write raw 32-bit value to `{}.{}` (`{:#06x}`, reset `{:#010x}`).",
            p.name, reg.name, reg_addr, reset_val
        )
        .unwrap();
        writeln!(s, "    #[inline]").unwrap();
        writeln!(s, "    pub fn {r_snake}_raw(&mut self, val: u32) -> &mut Self {{").unwrap();
        writeln!(s, "        self.buf.write(Self::TARGET_ID, {reg_addr:#06x}, {p_snake}::{r_snake}::W::from_raw(val).raw());").unwrap();
        writeln!(s, "        self").unwrap();
        writeln!(s, "    }}").unwrap();
    }
    writeln!(s, "}}\n").unwrap();

    // Register sub-module
    writeln!(s, "pub mod {p_snake} {{").unwrap();
    writeln!(s, "    pub const TARGET_ID: u32 = {target_id:#06x};").unwrap();
    writeln!(s, "    pub const BASE_ADDR: u32 = {base:#06x};").unwrap();

    for reg in p.registers() {
        emit_register_mod(s, p, reg, base, offset_only);
    }
    writeln!(s, "}}\n").unwrap();
}

fn has_domain(field: &Field) -> bool {
    !field.enumerated_values.is_empty() || field.write_constraint.is_some()
}

fn emit_register_mod(
    s: &mut String,
    p: &Peripheral,
    reg: &RegisterInfo,
    base: u32,
    offset_only: bool,
) {
    let r_snake = to_snake(&reg.name);
    let reg_addr = if offset_only {
        reg.address_offset
    } else {
        base + reg.address_offset
    };
    let reset_val = reg.properties.reset_value.unwrap_or(0) as u32;

    if let Some(desc) = &reg.description {
        writeln!(s, "    /// {}", desc.replace('\n', " ")).unwrap();
    }
    writeln!(s, "    pub mod {r_snake} {{").unwrap();
    writeln!(s, "        pub const ADDR: u32 = {reg_addr:#06x};").unwrap();
    writeln!(s, "        pub const OFFSET: u32 = {:#06x};", reg.address_offset).unwrap();
    writeln!(s, "        pub const RESET: u32 = {reset_val:#010x};").unwrap();

    // Emit any enumeratedValues types for fields in this register
    let mut emitted_enums: HashSet<String> = HashSet::new();
    for field in reg.fields() {
        if let Some(ev) = field.enumerated_values.first() {
            let ename = enum_type_name(field, ev);
            if emitted_enums.insert(ename.clone()) {
                writeln!(s, "        #[derive(Clone, Copy, Debug, PartialEq, Eq)]").unwrap();
                writeln!(s, "        #[repr(u32)]").unwrap();
                writeln!(s, "        pub enum {ename} {{").unwrap();
                for item in &ev.values {
                    if let Some(v) = item.value {
                        let vname = to_pascal(&item.name);
                        writeln!(s, "            {vname} = {v},").unwrap();
                    }
                }
                writeln!(s, "        }}").unwrap();
            }
        }
    }

    // Writer struct W
    writeln!(s, "        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]").unwrap();
    writeln!(s, "        pub struct W {{ bits: u32, error: Option<crate::FieldError> }}").unwrap();
    writeln!(s, "        impl W {{").unwrap();
    writeln!(s, "            #[inline] pub const fn reset() -> Self {{ Self {{ bits: RESET, error: None }} }}").unwrap();
    writeln!(s, "            #[inline] pub fn from_raw(bits: u32) -> Self {{ let mut w = Self::reset(); w.bits(bits); w }}").unwrap();
    // Check omitted fields too. Reset encodings need not be legal for a launch.
    if reg.fields().any(has_domain) {
        writeln!(s, "            #[inline] pub fn raw(&self) -> Result<u32, crate::FieldError> {{ let mut w = *self; w.bits(self.bits); w.error.map_or(Ok(w.bits), Err) }}").unwrap();
    } else {
        writeln!(s, "            #[inline] pub fn raw(&self) -> Result<u32, crate::FieldError> {{ self.error.map_or(Ok(self.bits), Err) }}").unwrap();
    }
    writeln!(s, "            #[inline] pub fn bits(&mut self, bits: u32) -> &mut Self {{ self.bits = bits;").unwrap();
    // A literal register image can still contain reserved enum codes.
    for field in reg.fields() {
        if has_domain(field) {
            let name = to_snake(&field.name);
            let off = field.bit_range.offset;
            let mask = mask_for_width(field.bit_range.width);
            let suffix = if field.enumerated_values.is_empty() { "" } else { "_bits" };
            let cast = if field.bit_range.width == 1 && suffix.is_empty() { " != 0" } else { "" };
            writeln!(s, "                self.{name}{suffix}((bits >> {off}) & {mask:#x}{cast});").unwrap();
        }
    }
    writeln!(s, "                self }}").unwrap();

    for field in reg.fields() {
        let name = to_snake(&field.name);
        let path = format!("{}.{}.{}", p.name, reg.name, field.name);
        let off = field.bit_range.offset;
        let width = field.bit_range.width;
        let mask = mask_for_width(width);
        let clear_mask = !(mask << off);
        if let Some(desc) = &field.description {
            writeln!(s, "            /// [{}:{}] {}", off + width - 1, off, desc.replace('\n', " ")).unwrap();
        }
        let mut setter = name.clone();
        let mut ty = "u32";
        if let Some(ev) = field.enumerated_values.first() {
            let ename = enum_type_name(field, ev);
            setter.push_str("_bits");
            writeln!(s, "            #[inline] pub fn {name}(&mut self, val: {ename}) -> &mut Self {{ self.{setter}(val as u32) }}").unwrap();
        } else if width == 1 {
            ty = "bool";
        }
        writeln!(s, "            #[inline] pub fn {setter}(&mut self, val: {ty}) -> &mut Self {{").unwrap();
        if ty == "bool" {
            writeln!(s, "                let val = u32::from(val);").unwrap();
        } else if width < 32 {
            writeln!(s, r#"                check_field!(self, "{path}", val, val <= {mask:#x}, "{width}-bit unsigned (0..={mask})");"#).unwrap();
        }
        if let Some(ev) = field.enumerated_values.first() {
            let codes = ev.values.iter().filter_map(|v| v.value).collect::<Vec<_>>();
            assert!(!codes.is_empty() && codes.iter().all(|&v| v <= u64::from(mask)), "{path}");
            writeln!(s, r#"                check_field!(self, "{path}", val, {codes:?}.contains(&val), "one of {codes:?}");"#).unwrap();
        }
        if let Some(svd_parser::svd::WriteConstraint::Range(range)) = &field.write_constraint {
            let (lo, hi) = (range.min, range.max);
            writeln!(s, r#"                check_field!(self, "{path}", val, ({lo}..={hi}).contains(&val), "range {lo}..={hi}");"#).unwrap();
        }
        writeln!(s, "                self.bits = (self.bits & {clear_mask:#010x}) | (val << {off});").unwrap();
        writeln!(s, "                self }}").unwrap();
    }
    writeln!(s, "        }}").unwrap();

    // Reader struct R
    writeln!(s, "        #[derive(Clone, Copy, Debug, PartialEq, Eq)]").unwrap();
    writeln!(s, "        pub struct R {{ bits: u32 }}").unwrap();
    writeln!(s, "        impl R {{").unwrap();
    writeln!(s, "            #[inline] pub const fn new(bits: u32) -> Self {{ Self {{ bits }} }}").unwrap();
    writeln!(s, "            #[inline] pub const fn raw(&self) -> u32 {{ self.bits }}").unwrap();
    for field in reg.fields() {
        let f_snake = to_snake(&field.name);
        let off = field.bit_range.offset;
        let width = field.bit_range.width;
        let mask = mask_for_width(width);
        if width == 1 {
            writeln!(s, "            #[inline] pub const fn {f_snake}(&self) -> bool {{ ((self.bits >> {off}) & 1) != 0 }}").unwrap();
        } else {
            writeln!(s, "            #[inline] pub const fn {f_snake}(&self) -> u32 {{ (self.bits >> {off}) & {mask:#x} }}").unwrap();
        }
    }
    writeln!(s, "        }}").unwrap();
    writeln!(s, "    }}").unwrap();
}

fn enum_type_name(field: &Field, ev: &EnumeratedValues) -> String {
    if let Some(name) = &ev.name {
        to_pascal(name)
    } else {
        to_pascal(&field.name)
    }
}

fn emit_disassembler(s: &mut String, dev: &Device, arch: &ArchTargetRule) {
    writeln!(s, "/// Disassemble a 64-bit RKNPU RegCmd word into a human-readable string.").unwrap();
    writeln!(s, "pub fn disasm_word(word: u64) -> String {{").unwrap();
    writeln!(s, "    let (target, addr, val) = unpack_word(word);").unwrap();
    writeln!(s, "    if target == TARGET_PC_SYNC {{").unwrap();
    writeln!(s, "        return format!(\"PC_SYNC ({{addr:#06x}}) = {{val:#010x}}\");").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s, "    match (target, addr) {{").unwrap();
    for p in &dev.peripherals {
        let (tid, offset_only) = target_for(arch, &p.name);
        let base = p.base_address as u32;
        for reg in p.registers() {
            let reg_addr = if offset_only {
                reg.address_offset
            } else {
                base + reg.address_offset
            };
            let full_name = format!("{}.{}", p.name, reg.name);
            let fields: Vec<&Field> = reg.fields().collect();
            if fields.is_empty() {
                writeln!(
                    s,
                    "        ({tid:#06x}, {reg_addr:#06x}) => format!(\"{full_name} ({reg_addr:#06x}) = {{val:#010x}}\"),"
                )
                .unwrap();
            } else {
                writeln!(s, "        ({tid:#06x}, {reg_addr:#06x}) => {{").unwrap();
                writeln!(s, "            let mut parts: Vec<String> = Vec::new();").unwrap();
                for f in fields {
                    let off = f.bit_range.offset;
                    let mask = mask_for_width(f.bit_range.width);
                    let fname = &f.name;
                    writeln!(
                        s,
                        "            let fv = (val >> {off}) & {mask:#x}; if fv != 0 {{ parts.push(format!(\"{fname}={{fv:#x}}\")); }}"
                    )
                    .unwrap();
                }
                writeln!(
                    s,
                    "            if parts.is_empty() {{ format!(\"{full_name} ({reg_addr:#06x}) = {{val:#010x}}\") }} else {{ format!(\"{full_name} ({reg_addr:#06x}) = {{val:#010x}} {{{{ {{}} }}}}\", parts.join(\", \")) }}"
                )
                .unwrap();
                writeln!(s, "        }}").unwrap();
            }
        }
    }
    writeln!(s, "        _ => format!(\"UNKNOWN(tgt={{target:#06x}}, reg={{addr:#06x}}) = {{val:#010x}}\"),").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s, "}}").unwrap();
}
