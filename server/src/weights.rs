//! The tensors of a model, as they are in its files.
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::config::Error;

/// What the numbers are stored as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    BF16,
    F16,
    F32,
    F64,
}

impl Kind {
    pub fn size(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

pub struct Weights<'a>(Vec<SafeTensors<'a>>);

/// Opens the files of a checkpoint.
pub fn files(dir: &Path) -> Result<Vec<Mmap>, Error> {
    let failed = |e| Error::Io(dir.display().to_string(), e);
    let entries = std::fs::read_dir(dir).map_err(failed)?;
    let mut paths: Vec<PathBuf> = entries.map(|e| e.map(|e| e.path())).collect::<Result<_, _>>().map_err(failed)?;
    paths.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
    if paths.is_empty() {
        return Err(Error::Missing(format!("in any .safetensors file in {}", dir.display())));
    }
    let open = |path: PathBuf| {
        let file = std::fs::File::open(path)?;
        // SAFETY: a checkpoint is not written to while a model is loaded from it, which is all the map is used for.
        unsafe { Mmap::map(&file) }
    };
    paths.into_iter().map(open).collect::<Result<_, _>>().map_err(failed)
}

impl<'a> Weights<'a> {
    pub fn read(files: &'a [Mmap]) -> Result<Self, Error> {
        Ok(Self(files.iter().map(|m| SafeTensors::deserialize(m)).collect::<Result<_, _>>()?))
    }

    /// A tensor that has to have so many numbers, if there is one of that name.
    pub fn find(&self, name: &str, expected: usize) -> Result<Option<(Kind, &'a [u8])>, Error> {
        let Some(t) = self.0.iter().find_map(|f| f.tensor(name).ok()) else { return Ok(None) };
        let kind = match t.dtype() {
            Dtype::BF16 => Kind::BF16,
            Dtype::F16 => Kind::F16,
            Dtype::F32 => Kind::F32,
            Dtype::F64 => Kind::F64,
            other => return Err(Error::Unsupported(format!("{name} of type {other:?}"))),
        };
        let found = t.data().len() / kind.size();
        if found != expected {
            return Err(Error::Shape { name: name.into(), found, expected });
        }
        Ok(Some((kind, t.data())))
    }
}
