use std::fs::File;
use std::error;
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
            8 => MetadataValue::String(self.read_string()?.to_string()),
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)?;
                let mut elements = Vec::new();
                for i in 0..count {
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

pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64
}

pub fn open(path: &str) -> Result<GgufFile> {
    let file = File::open(path)?;
    let mmap = unsafe{
        Mmap::map(&file)
    }?;
    let mut reader = ByteReader::new(&mmap);
    let first_four = reader.read_bytes(4)?;
    let version = reader.read_u32()?;
    let tensor_count = reader.read_u64()?;
    let metadata_kv_count = reader.read_u64()?;

    if first_four != b"GGUF" || version != 3 {
        return Err("bad header".into());
    }

    Ok(GgufFile { mmap, version, tensor_count, metadata_kv_count })
}