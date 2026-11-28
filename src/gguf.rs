use std::fs::File;
use std::error;
use memmap2::Mmap;

// for consistency and easy to use too
type Result<T> = std::result::Result<T, Box<dyn error::Error>>;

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
        return Ok(slice);
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        let bytes = self.read_bytes(1)?;
        return Ok(u8::from_le_bytes(bytes.try_into()?));
    }

    pub fn read_u16(&mut self) -> Result<u16> {
        let bytes = self.read_bytes(2)?;
        return Ok(u16::from_le_bytes(bytes.try_into()?));
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_bytes(4)?;
        return Ok(u32::from_le_bytes(bytes.try_into()?));
    }

    pub fn read_u64(&mut self) -> Result<u64> {
        let bytes = self.read_bytes(8)?;
        return Ok(u64::from_le_bytes(bytes.try_into()?));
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
    let _first_four = reader.read_bytes(4)?;
    let version = reader.read_u32()?;
    let tensor_count = reader.read_u64()?;
    let metadata_kv_count = reader.read_u64()?;

    Ok(GgufFile { mmap, version, tensor_count, metadata_kv_count })
}