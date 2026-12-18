//! Reject duplicate keys before a CLI or HTTP caller can lose a failed check
//! to a second value under the same name.
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

#[derive(Debug)]
pub struct Arguments(pub Value);
impl<'de> Deserialize<'de> for Arguments {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Unique)
    }
}
struct Unique;
impl<'de> Visitor<'de> for Unique {
    type Value = Arguments;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("JSON with unique object keys")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut input: A) -> Result<Arguments, A::Error> {
        let mut map = Map::new();
        while let Some(k) = input.next_key::<String>()? {
            if map.contains_key(&k) {
                return Err(A::Error::custom("duplicate JSON key"));
            }
            map.insert(k, input.next_value::<Arguments>()?.0);
        }
        Ok(Arguments(Value::Object(map)))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut input: A) -> Result<Arguments, A::Error> {
        let mut values = Vec::new();
        while let Some(Arguments(v)) = input.next_element()? {
            values.push(v);
        }
        Ok(Arguments(Value::Array(values)))
    }
    fn visit_bool<E: Error>(self, v: bool) -> Result<Arguments, E> {
        Ok(Arguments(v.into()))
    }
    fn visit_i64<E: Error>(self, v: i64) -> Result<Arguments, E> {
        Ok(Arguments(v.into()))
    }
    fn visit_u64<E: Error>(self, v: u64) -> Result<Arguments, E> {
        Ok(Arguments(v.into()))
    }
    fn visit_f64<E: Error>(self, v: f64) -> Result<Arguments, E> {
        if !v.is_finite() {
            return Err(E::custom("non-finite JSON number"));
        }
        Ok(Arguments(v.into()))
    }
    fn visit_str<E: Error>(self, v: &str) -> Result<Arguments, E> {
        Ok(Arguments(v.into()))
    }
    fn visit_unit<E: Error>(self) -> Result<Arguments, E> {
        Ok(Arguments(Value::Null))
    }
}
