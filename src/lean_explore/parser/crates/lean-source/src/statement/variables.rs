//! Sets of the variables of a scope, as bits.

use super::binders::Binder;
use std::collections::HashMap;
use std::rc::Rc;

/// A set of variables of one scope. Sets of different scopes do not mix.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NameSet(Vec<u64>);

impl NameSet {
    pub fn insert(&mut self, index: usize) {
        self.0[index / 64] |= 1 << (index % 64);
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|bits| *bits == 0)
    }

    pub fn add(&mut self, other: &NameSet) {
        for (bits, more) in self.0.iter_mut().zip(&other.0) {
            *bits |= more;
        }
    }

    pub fn without(&self, other: &NameSet) -> NameSet {
        NameSet(self.0.iter().zip(&other.0).map(|(a, b)| a & !b).collect())
    }

    pub fn within(&self, other: &NameSet) -> NameSet {
        NameSet(self.0.iter().zip(&other.0).map(|(a, b)| a & b).collect())
    }

    pub fn is_within(&self, other: &NameSet) -> bool {
        self.0.iter().zip(&other.0).all(|(a, b)| a & !b == 0)
    }

    pub fn meets(&self, other: &NameSet) -> bool {
        self.0.iter().zip(&other.0).any(|(a, b)| a & b != 0)
    }
}

/// The names that the binders of a scope declare.
#[derive(Default)]
pub struct Variables(HashMap<String, usize>);

impl Variables {
    pub fn of(binders: &[Rc<Binder>]) -> Self {
        let mut indices = HashMap::new();
        for name in binders.iter().flat_map(|binder| &binder.names) {
            let next = indices.len();
            indices.entry(name.clone()).or_insert(next);
        }
        Variables(indices)
    }

    /// The set of those names that are variables.
    pub fn set<'n>(&self, names: impl IntoIterator<Item = &'n str>) -> NameSet {
        let mut set = NameSet(vec![0; self.0.len().div_ceil(64)]);
        for name in names {
            self.mark(name, &mut set);
        }
        set
    }

    /// Adds a name to a set if it is a variable.
    pub fn mark(&self, name: &str, set: &mut NameSet) {
        if let Some(index) = self.0.get(name) {
            set.insert(*index);
        }
    }

    pub fn has(&self, name: &str, set: &NameSet) -> bool {
        let index = self.0.get(name);
        index.is_some_and(|index| set.0[index / 64] & 1 << (index % 64) != 0)
    }
}
