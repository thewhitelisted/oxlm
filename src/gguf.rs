use std::fs::File;
use std::error;
use std::collections::HashMap;
use memmap2::Mmap;

// for consistency and easy to use too
type Result<T> = std::result::Result<T, Box<dyn error::Error>>;

#[derive(Debug)]
pub enum MetadataValue {
    Uint8(u8),
    Uint16(u16),
    Uint32(u32),
    Uint64(u64),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    Float32(f32),
    Float64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>)
}

// simple bytereader
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize // starts at 0
}

impl<'a> ByteReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    // check if at end if not then return bytes from pos to pos + n
    pub fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("offset overflow")?;
        if end > self.data.len() {
            return Err("unexpected EOF".into());
        }
        let slice = &self.data[self.pos..end];
        self.pos += n;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.read_bytes(N)?.try_into()?)
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    pub fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    pub fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?)?;
        let bytes = self.read_bytes(len)?;
        let string = std::str::from_utf8(bytes)?;
        Ok(string.to_string())
    }

    pub fn read_metadata_value(&mut self, value_type: u32) -> Result<MetadataValue> {
        let value = match value_type {
            0 => MetadataValue::Uint8(u8::from_le_bytes(self.read_array()?)),
            1 => MetadataValue::Int8(i8::from_le_bytes(self.read_array()?)),
            2 => MetadataValue::Uint16(u16::from_le_bytes(self.read_array()?)),
            3 => MetadataValue::Int16(i16::from_le_bytes(self.read_array()?)),
            4 => MetadataValue::Uint32(u32::from_le_bytes(self.read_array()?)),
            5 => MetadataValue::Int32(i32::from_le_bytes(self.read_array()?)),
            6 => MetadataValue::Float32(f32::from_le_bytes(self.read_array()?)),
            7 => match self.read_array::<1>()?[0] {
                0 => MetadataValue::Bool(false),
                1 => MetadataValue::Bool(true),
                _ => return Err("invalid read".into())
            },
            8 => MetadataValue::String(self.read_string()?),
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)?;
                let mut elements = Vec::new();
                for _ in 0..count {
                    elements.push(self.read_metadata_value(elem_type)?);
                }
                MetadataValue::Array(elements)
            }
            10 => MetadataValue::Uint64(u64::from_le_bytes(self.read_array()?)),
            11 => MetadataValue::Int64(i64::from_le_bytes(self.read_array()?)),
            12 => MetadataValue::Float64(f64::from_le_bytes(self.read_array()?)),
            _ => return Err(format!("unknown gguf type: {value_type}").into())
        };
        Ok(value)
    }
}

#[derive(Debug)]
pub struct TensorInfo {
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64
}

pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: usize
}

impl GgufFile {
    pub fn get_str(&self, key: &str) -> Result<&str> {
        match self.metadata.get(key) {
            Some(MetadataValue::String(s)) => Ok(s.as_str()),
            _ => Err(format!("metadata at key {key} does not contain a string").into())
        }
    }

    pub fn get_u32(&self, key: &str) -> Result<u32> {
        match self.metadata.get(key) {
            Some(MetadataValue::Uint32(v)) => Ok(*v),
            _ => Err(format!("metadata at key {key} does not contain a u32").into())
        }
    }

    pub fn get_f32(&self, key: &str) -> Result<f32> {
        match self.metadata.get(key) {
            Some(MetadataValue::Float32(f)) => Ok(*f),
            _ => Err(format!("metadata at key {key} does not contain a f32").into())
        }
    }

    pub fn get_string_array(&self, key: &str) -> Result<Vec<&str>> {
        match self.metadata.get(key) {
            Some(MetadataValue::Array(items)) => {
                let strings: Result<Vec<&str>> = items
                    .iter()
                    .map(|v| match v {
                        MetadataValue::String(s) => Ok(s.as_str()),
                        _ => Err("expected MetadataValue::String".into()),
                    })
                    .collect();

                strings
            }
            _ => Err(format!("metadata at key {key} is not a string array").into())
        }
    }

    pub fn tensor_f32(&self, name: &str) -> Result<&[f32]> {
        let info = self.tensors.get(name);
        if info.is_none() {
            return Err("bad tensor name input".into());
        }
        let tensor = info.unwrap();
        if tensor.ggml_type != 0 {
            return Err(format!("ggml_type needs to be 0 instead of {}", tensor.ggml_type).into());
        }

        // iterate through dimensions and check product it. then checkmul by bytesize of f32
        let num_elems = tensor.dims
            .iter()
            .try_fold(1usize, |acc, &d| {
                let d_usize = usize::try_from(d).ok()?;
                acc.checked_mul(d_usize)
            })
            .ok_or("dimension overflowed usize")?;

        let byte_len = num_elems
            .checked_mul(size_of::<f32>())
            .ok_or("byte length overflowed usize")?;

        let start = self.data_offset + usize::try_from(tensor.offset)?;
        let end = start + byte_len;

        if end > self.mmap.len() {
            return Err("tensor data extends past eof".into());
        }

        let bytes = &self.mmap[start..end];

        // verify that endian is little-endian
        assert!(cfg!(target_endian = "little"), "target endian is not little");

        // every 4-byte bit pattern is a valid IEEE-754 f32, bytes is live for &self,
        // and align_to guarantee alignment for floats
        let (prefix, floats, suffix) = unsafe {
            bytes.align_to::<f32>()
        };

        if !prefix.is_empty() || !suffix.is_empty() {
            return Err("tensor is not 4-byte aligned".into());
        }

        return Ok(floats);
    }
}

pub fn open(path: &str) -> Result<GgufFile> {
    let file = File::open(path)?;
    let mmap = unsafe{
        Mmap::map(&file)
    }?;
    let mut reader = ByteReader::new(&mmap);
    let first_four = reader.read_bytes(4)?;
    let version = reader.read_u32()?;

    if first_four != b"GGUF" || version != 3 {
        return Err("bad header".into());
    }

    let tensor_count = reader.read_u64()?;
    let metadata_kv_count = reader.read_u64()?;

    let mut metadata = HashMap::new();
    for _ in 0..metadata_kv_count {
        let key = reader.read_string()?;
        let val_type = reader.read_u32()?;
        let val = reader.read_metadata_value(val_type)?;
        metadata.insert(key, val);
    }

    let mut tensors = HashMap::new();
    for _ in 0..tensor_count {
        let name = reader.read_string()?;
        let n_dims = reader.read_u32()?;
        let mut dims = Vec::new();
        for _ in 0..n_dims {
            let val = reader.read_u64()?;
            dims.push(val);
        }
        let ggml_type = reader.read_u32()?;
        let offset = reader.read_u64()?;
        tensors.insert(name, TensorInfo { dims, ggml_type, offset });
    }

    let mut alignment = 32usize;
    if let Some(MetadataValue::Uint32(a)) = metadata.get("general.alignment") {
        alignment = *a as usize;
        if !alignment.is_power_of_two() {
            return Err("bad alignment".into());
        }
    } 

    let data_offset = ((reader.pos + alignment - 1) / alignment) * alignment;

    Ok(GgufFile { mmap, version, tensor_count, metadata_kv_count, metadata, tensors, data_offset })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn killer_exit_gate() -> Result<()> {
        let model = open("models/smollm2-135m-f32.gguf").unwrap();
        let tensor = model.tensor_f32("token_embd.weight")?;
        let row = &tensor[504 * 576..505 * 576];
        let file = std::fs::read("oracle_dumps/embd.bin")?;
        let oracle: Vec<f32> = file
            .chunks_exact(4)
            .take(576)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();

        let max_abs_diff = row
            .iter()
            .zip(oracle.iter())
            .map(|(a,b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            max_abs_diff < 1e-5,
            "max_abs_diff too large: {}",
            max_abs_diff
        );
        Ok(())
    }
}