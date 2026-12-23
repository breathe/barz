//! Operations the MLX decoders share: choosing the next token from logits on the device,
//! sparing the logits' way back to the host.

use crate::causal_lm::Choice;
use crate::constraint::Allowed;
use crate::sampler::Sampler;
use crate::tokenizer::TokenId;
use barz_mlx::{Array, Stream, dtype};

/// The token `choice` chooses from `logits` (`[1, 1, vocabulary]`), as a scalar `uint32`
/// array not yet computed: `Choice::of` in MLX's operations, in 32-bit floats.
pub(crate) fn chosen(s: &Stream, logits: &Array, choice: &Choice<'_>) -> barz_mlx::Result<Array> {
    let logits = s.astype(&s.reshape(logits, &[-1])?, dtype::MLX_FLOAT32)?;
    let ids = |tokens: &[TokenId]| {
        // In id order, so equals resolve to the lowest id.
        let mut ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        ids.sort_unstable();
        Array::from_i32(&ids, &[ids.len() as i32])
    };
    let next = match choice.allowed {
        Allowed::Any => picked(s, &logits, choice)?,
        Allowed::Only([only]) => Array::from_i32(&[*only as i32], &[]),
        Allowed::Only(allowed) => {
            let allowed = ids(allowed);
            let among = picked(s, &s.take(&logits, &allowed, 0)?, choice)?;
            s.take(&allowed, &among, 0)?
        }
        Allowed::AllBut([]) => picked(s, &logits, choice)?,
        Allowed::AllBut(banned) => {
            let never = Array::from_f32(&vec![f32::NEG_INFINITY; banned.len()], &[banned.len() as i32]);
            picked(s, &s.put(&logits, &ids(banned), &never, 0)?, choice)?
        }
    };
    s.astype(&next, dtype::MLX_UINT32)
}

/// The index `choice`'s sampler picks among `logits`, a vector of 32-bit floats.
fn picked(s: &Stream, logits: &Array, choice: &Choice<'_>) -> barz_mlx::Result<Array> {
    let (temperature, top_k, top_p) = match *choice.sampler {
        Sampler::Random {
            temperature,
            top_k,
            top_p,
            ..
        } if temperature > 0.0 => (temperature, top_k, top_p),
        _ => return s.argmax(logits, 0),
    };
    // The `top_k` largest, if there are more than that, then all of them from the
    // largest down.
    let count = logits.shape()[0];
    let (among, logits) = if top_k > 0 && (top_k as i32) < count {
        let largest = s.argpartition(&s.negative(logits)?, top_k as i32 - 1, 0)?;
        let largest = s.slice(&largest, &[0], &[top_k as i32])?;
        let logits = s.take(logits, &largest, 0)?;
        (Some(largest), logits)
    } else {
        (None, logits.clone())
    };
    let order = s.argsort(&s.negative(&logits)?, 0)?;
    let sorted = s.take(&logits, &order, 0)?;
    let probabilities = s.softmax(&s.divide(&sorted, &Array::scalar(temperature))?, 0)?;
    // The fewest whose probability reaches `top_p`: those before which it had not.
    let reached = s.cumsum(&probabilities)?;
    let kept = s.less(&s.subtract(&reached, &probabilities)?, &Array::scalar(top_p))?;
    let zero = Array::scalar(0.0);
    let mass = s.sum(&s.select(&kept, &probabilities, &zero)?)?;
    // The first of them the draw, scaled to their probability, falls short of.
    let target = s.multiply(&Array::scalar(choice.draw as f32), &mass)?;
    let count_of = |condition: &Array| s.sum(&s.astype(condition, dtype::MLX_INT32)?);
    let passed = count_of(&s.logical_and(&kept, &s.less_equal(&reached, &target)?)?)?;
    let last = s.subtract(&count_of(&kept)?, &Array::from_i32(&[1], &[]))?;
    let position = s.take(&order, &s.minimum(&passed, &last)?, 0)?;
    match among {
        Some(among) => s.take(&among, &position, 0),
        None => Ok(position),
    }
}
