//! What a model's vision models made of images, kept for as long as the images are.

use crate::{Audio, Image};
use std::sync::{Arc, Weak};

/// One image's cache identity: its pixels (held weakly) and its dimensions, so a reshaped
/// view of the same allocation never passes for the original.
#[derive(Debug)]
struct Key {
    pixels: Weak<[u8]>,
    width: usize,
    height: usize,
}

/// Rows made of an image, or of a video's frames together, found again by the pixels
/// themselves and their dimensions: made once for as long as anyone holds them, and gone
/// after.
///
/// The pixels are held weakly. That keeps none of them in use, and keeps their address
/// theirs until the entry is gone, so another image never passes for one that was freed.
#[derive(Debug)]
pub(crate) struct Encoded<R>(Vec<(Vec<Key>, R)>);

impl<R: Clone> Encoded<R> {
    pub(crate) fn new() -> Self {
        Encoded(Vec::new())
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn get(&mut self, images: &[Image]) -> Option<R> {
        self.0
            .retain(|(keys, _)| keys.iter().all(|k| k.pixels.strong_count() > 0));
        let same = |(keys, _): &&(Vec<Key>, R)| {
            keys.len() == images.len()
                && keys.iter().zip(images).all(|(k, image)| {
                    k.width == image.width
                        && k.height == image.height
                        && std::ptr::addr_eq(k.pixels.as_ptr(), Arc::as_ptr(&image.pixels))
                })
        };
        self.0.iter().find(same).map(|(_, rows)| rows.clone())
    }

    pub(crate) fn insert(&mut self, images: &[Image], rows: R) {
        let keys = images
            .iter()
            .map(|image| Key {
                pixels: Arc::downgrade(&image.pixels),
                width: image.width,
                height: image.height,
            })
            .collect();
        self.0.push((keys, rows));
    }
}

/// One audio clip's cache identity: its samples (held weakly) and sample rate.
#[derive(Debug)]
struct AudioKey {
    samples: Weak<[f32]>,
    sample_rate: u32,
}

/// Rows made of an audio clip, cached for as long as its sample allocation stays alive.
#[derive(Debug)]
pub(crate) struct EncodedAudio<R>(Vec<(AudioKey, R)>);

impl<R: Clone> EncodedAudio<R> {
    pub(crate) fn new() -> Self {
        EncodedAudio(Vec::new())
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn get(&mut self, audio: &Audio) -> Option<R> {
        self.0.retain(|(k, _)| k.samples.strong_count() > 0);
        let same = |(k, _): &&(AudioKey, R)| {
            k.sample_rate == audio.sample_rate && std::ptr::addr_eq(k.samples.as_ptr(), Arc::as_ptr(&audio.samples))
        };
        self.0.iter().find(same).map(|(_, rows)| rows.clone())
    }

    pub(crate) fn insert(&mut self, audio: &Audio, rows: R) {
        self.0.push((
            AudioKey {
                samples: Arc::downgrade(&audio.samples),
                sample_rate: audio.sample_rate,
            },
            rows,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(value: u8) -> Image {
        Image::from_rgb(&[value; 300], 10, 10).unwrap()
    }

    #[test]
    fn an_image_is_found_while_it_is_held_and_never_taken_for_another() {
        let mut encoded = Encoded::new();
        let first = image(1);
        encoded.insert(std::slice::from_ref(&first), 1);
        assert_eq!(encoded.get(std::slice::from_ref(&first)), Some(1));
        assert_eq!(encoded.get(&[first.clone(), first.clone()]), None);
        // Same allocation reshaped to different dimensions must not hit.
        let tall = Image::from_rgb(&[2u8; 18], 2, 3).unwrap();
        let wide = Image {
            width: 3,
            height: 2,
            pixels: tall.pixels.clone(),
        };
        encoded.insert(std::slice::from_ref(&tall), 2);
        assert_eq!(encoded.get(std::slice::from_ref(&tall)), Some(2));
        assert_eq!(encoded.get(std::slice::from_ref(&wide)), None);
        drop(first);
        // Images of the size just freed, which an allocator likes to put in its place.
        for value in 0..100 {
            assert_eq!(encoded.get(&[image(value)]), None);
        }
        drop(tall);
        drop(wide);
        assert_eq!(encoded.get(&[image(0)]), None);
        assert_eq!(encoded.len(), 0);
    }
}
