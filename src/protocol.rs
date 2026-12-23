use bytes::{Buf, BufMut, Bytes, BytesMut};

/// Maximum application payload per UDP datagram (keeps serialization < ~114 ms on 33.6k).
pub const MAX_DATAGRAM_PAYLOAD: usize = 480;
/// IP (20 B) + UDP (8 B) header overhead per datagram.
pub const IP_UDP_OVERHEAD_BYTES: usize = 28;
/// Estimated IP (20 B) + UDP (8 B) + Noise UDP header (3 B) + Poly1305 tag (16 B) overhead.
pub const ESTIMATED_OVERHEAD_BYTES: usize = IP_UDP_OVERHEAD_BYTES + 3 + 16;
/// Hard outbound wire-rate ceiling (bps) safely inside a 33.6 kbps V.90 upload channel.
pub const WIRE_BUDGET_BPS: u64 = 27_000;
/// Maximum number of chunks in a single ARQ-protected keyframe (fits in `u8` chunk index).
pub const MAX_KEYFRAME_CHUNKS: usize = 255;
/// Maximum UTF-8 byte length of a single-datagram chat message (≤ 405 B plaintext).
pub const MAX_CHAT_TEXT_BYTES: usize = 400;

// Low 2 bits of the first plaintext byte identify packet kind.
const KIND_MASK: u8 = 0x03;
const KIND_MEDIA: u8 = 0x00;
const KIND_KEYFRAME_CHUNK: u8 = 0x01;
const KIND_KEYFRAME_ACK: u8 = 0x02;
const KIND_CONTROL: u8 = 0x03;
// Distinct headers sharing the `KIND_CONTROL` low bits for encrypted chat & wide KF ACKs.
const KIND_CHAT_MSG: u8 = 0x04 | KIND_CONTROL;
const KIND_CHAT_ACK: u8 = 0x08 | KIND_CONTROL;
const KIND_KEYFRAME_ACK_EXT: u8 = 0x0C | KIND_CONTROL;

// Upper bits on `KIND_MEDIA` packets carry compact flags (no separate tag byte).
const FLAG_HAS_AUDIO: u8 = 0x04;
const FLAG_HAS_VIDEO: u8 = 0x08;
const FLAG_VIDEO_IS_KEY: u8 = 0x10;
const FLAG_HAS_KF_ACK: u8 = 0x20;
const FLAG_WIDE_VIDEO_HDR: u8 = 0x40; // set only when chunk_total > 16
const KNOWN_MEDIA_FLAGS: u8 =
    FLAG_HAS_AUDIO | FLAG_HAS_VIDEO | FLAG_VIDEO_IS_KEY | FLAG_HAS_KF_ACK | FLAG_WIDE_VIDEO_HDR;

/// One chunk of an AV2 frame (P-frame in `MediaDatagram`, or I-frame with ARQ).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoChunk {
    pub frame_id: u16,
    pub chunk_idx: u8,
    pub chunk_total: u8,
    pub data: Vec<u8>,
}

/// Multiplexed media payload with compact 1-byte `kind | flags` header:
/// - `[header: u8]`
/// - if `audio`: `[seq: u16 BE]` + optional `[audio_len: u8]` (omitted on audio-only) + `[audio]`
/// - if `keyframe_ack`: `[ack_frame_id: u16 BE][received_mask: u32 BE]`
/// - if `video_chunk`: `[frame_id: u16 BE]` + `[idx:4 | (total-1):4]` (or `[idx: u8][total: u8]`
///   when `FLAG_WIDE_VIDEO_HDR` is set for `total > 16`) + `[chunk_bytes]`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaDatagram {
    pub seq: u16,
    pub audio: Option<Vec<u8>>,
    pub video_chunk: Option<VideoChunk>,
    pub video_is_keyframe: bool,
    pub keyframe_ack: Option<(u16, u32)>,
}

impl MediaDatagram {
    /// Fixed overhead bytes of the compact video chunk sub-header (2 B frame_id + 1 B idx/total).
    pub const VIDEO_SUBHEADER_BYTES: usize = 3;

    #[cfg(test)]
    pub fn encoded_len(&self) -> usize {
        let mut len = 1; // combined kind | flags byte
        if let Some(a) = &self.audio {
            len += 2; // seq
            if self.keyframe_ack.is_some() || self.video_chunk.is_some() {
                len += 1; // audio_len: u8
            }
            len += a.len();
        }
        if self.keyframe_ack.is_some() {
            len += 6; // frame_id (2) + mask (4)
        }
        if let Some(v) = &self.video_chunk {
            len += if v.chunk_total > 16 { 4 } else { Self::VIDEO_SUBHEADER_BYTES } + v.data.len();
        }
        len
    }

    pub fn remaining_video_capacity(audio_len: Option<usize>, has_ack: bool) -> usize {
        Self::remaining_video_capacity_for(MAX_DATAGRAM_PAYLOAD, audio_len, has_ack)
    }

    pub fn remaining_video_capacity_for(
        max_payload: usize,
        audio_len: Option<usize>,
        has_ack: bool,
    ) -> usize {
        let used = 1
            + audio_len.map(|n| 2 + 1 + n).unwrap_or(0)
            + if has_ack { 6 } else { 0 }
            + Self::VIDEO_SUBHEADER_BYTES;
        max_payload.saturating_sub(used)
    }

    pub fn encode_into(&self, buf: &mut BytesMut) {
        let mut header = KIND_MEDIA;
        if self.audio.is_some() {
            header |= FLAG_HAS_AUDIO;
        }
        if let Some(chunk) = &self.video_chunk {
            header |= FLAG_HAS_VIDEO;
            if self.video_is_keyframe {
                header |= FLAG_VIDEO_IS_KEY;
            }
            if chunk.chunk_total > 16 {
                header |= FLAG_WIDE_VIDEO_HDR;
            }
        }
        if self.keyframe_ack.is_some() {
            header |= FLAG_HAS_KF_ACK;
        }
        buf.put_u8(header);

        let has_trailing = self.keyframe_ack.is_some() || self.video_chunk.is_some();
        if let Some(audio) = &self.audio {
            buf.put_u16(self.seq);
            if has_trailing {
                assert!(audio.len() <= u8::MAX as usize, "audio payload exceeds 255 bytes");
                buf.put_u8(audio.len() as u8);
            }
            buf.put_slice(audio);
        }
        if let Some((ack_id, ack_mask)) = self.keyframe_ack {
            buf.put_u16(ack_id);
            buf.put_u32(ack_mask);
        }
        if let Some(chunk) = &self.video_chunk {
            buf.put_u16(chunk.frame_id);
            if chunk.chunk_total > 16 {
                buf.put_u8(chunk.chunk_idx);
                buf.put_u8(chunk.chunk_total);
            } else {
                let packed = ((chunk.chunk_idx & 0x0f) << 4) | ((chunk.chunk_total - 1) & 0x0f);
                buf.put_u8(packed);
            }
            buf.put_slice(&chunk.data);
        }
    }

    pub fn decode_with_header(header: u8, mut buf: &[u8]) -> Result<Self, String> {
        let unknown = header & !(KIND_MASK | KNOWN_MEDIA_FLAGS);
        if unknown != 0 {
            return Err(format!("unknown datagram flags: 0x{header:02x}"));
        }

        let has_audio = header & FLAG_HAS_AUDIO != 0;
        let has_video = header & FLAG_HAS_VIDEO != 0;
        let video_is_keyframe = header & FLAG_VIDEO_IS_KEY != 0;
        let has_kf_ack = header & FLAG_HAS_KF_ACK != 0;
        let wide_video_hdr = header & FLAG_WIDE_VIDEO_HDR != 0;
        let has_trailing = has_kf_ack || has_video;

        let (seq, audio) = if has_audio {
            if buf.len() < 2 {
                return Err("truncated media seq".into());
            }
            let seq = buf.get_u16();
            let audio_bytes = if has_trailing {
                if buf.is_empty() {
                    return Err("truncated audio length".into());
                }
                let alen = buf.get_u8() as usize;
                if buf.len() < alen {
                    return Err("truncated audio payload".into());
                }
                let mut out = vec![0u8; alen];
                buf.copy_to_slice(&mut out);
                out
            } else {
                let out = buf.to_vec();
                buf = &[];
                out
            };
            (seq, Some(audio_bytes))
        } else {
            (0, None)
        };

        let keyframe_ack = if has_kf_ack {
            if buf.len() < 6 {
                return Err("truncated piggybacked keyframe ack".into());
            }
            let ack_id = buf.get_u16();
            let ack_mask = buf.get_u32();
            Some((ack_id, ack_mask))
        } else {
            None
        };

        let video_chunk = if has_video {
            let hdr_len = if wide_video_hdr { 4 } else { Self::VIDEO_SUBHEADER_BYTES };
            if buf.len() < hdr_len {
                return Err("truncated video chunk header".into());
            }
            let frame_id = buf.get_u16();
            let (chunk_idx, chunk_total) = if wide_video_hdr {
                (buf.get_u8(), buf.get_u8())
            } else {
                let packed = buf.get_u8();
                (packed >> 4, (packed & 0x0f) + 1)
            };
            if chunk_total == 0 || chunk_idx >= chunk_total {
                return Err("invalid video chunk index/total".into());
            }
            if video_is_keyframe && chunk_total as usize > MAX_KEYFRAME_CHUNKS {
                return Err("invalid keyframe chunk total".into());
            }
            Some(VideoChunk {
                frame_id,
                chunk_idx,
                chunk_total,
                data: buf.to_vec(),
            })
        } else {
            None
        };

        Ok(Self {
            seq,
            audio,
            video_chunk,
            video_is_keyframe,
            keyframe_ack,
        })
    }
}

/// 1-byte control message sent encrypted inside `InnerPacket::Control`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ControlMsg {
    /// Sent once after Noise handshake completes so client confirms session liveness.
    Hello = 0x00,
    /// Picture Loss Indication (PLI): ask peer to emit an AV2 keyframe (I-frame).
    RequestKeyframe = 0x01,
    /// Clean hang-up notification.
    Bye = 0x02,
    /// Sender turned camera off; receiver should display a black screen.
    CameraOff = 0x03,
    /// Sender muted microphone.
    MicMuted = 0x04,
    /// Sender unmuted microphone.
    MicUnmuted = 0x05,
}

impl ControlMsg {
    pub fn to_byte(self) -> u8 {
        self as u8
    }

    pub fn from_byte(b: u8) -> Result<Self, String> {
        match b {
            0x00 => Ok(Self::Hello),
            0x01 => Ok(Self::RequestKeyframe),
            0x02 => Ok(Self::Bye),
            0x03 => Ok(Self::CameraOff),
            0x04 => Ok(Self::MicMuted),
            0x05 => Ok(Self::MicUnmuted),
            other => Err(format!("unknown control byte: 0x{other:02x}")),
        }
    }
}

/// Tagged plaintext packet encrypted inside a single Noise UDP datagram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InnerPacket {
    Media(MediaDatagram),
    KeyframeChunk(VideoChunk),
    KeyframeAck {
        frame_id: u16,
        received_mask: u32,
    },
    /// Extended ACK window for keyframes with > 32 chunks.
    /// `base_chunk == 255 && received_mask == u32::MAX` signals complete keyframe reception.
    KeyframeAckWindow {
        frame_id: u16,
        base_chunk: u8,
        received_mask: u32,
    },
    Control(ControlMsg),
    ChatMessage { msg_id: u32, text: String },
    ChatAck { msg_id: u32 },
}

impl InnerPacket {
    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(MAX_DATAGRAM_PAYLOAD);
        match self {
            InnerPacket::Media(dg) => {
                dg.encode_into(&mut buf);
            }
            InnerPacket::KeyframeChunk(chunk) => {
                buf.put_u8(KIND_KEYFRAME_CHUNK);
                buf.put_u16(chunk.frame_id);
                buf.put_u8(chunk.chunk_idx);
                buf.put_u8(chunk.chunk_total);
                buf.put_slice(&chunk.data);
            }
            InnerPacket::KeyframeAck {
                frame_id,
                received_mask,
            } => {
                buf.put_u8(KIND_KEYFRAME_ACK);
                buf.put_u16(*frame_id);
                buf.put_u32(*received_mask);
            }
            InnerPacket::KeyframeAckWindow {
                frame_id,
                base_chunk,
                received_mask,
            } => {
                buf.put_u8(KIND_KEYFRAME_ACK_EXT);
                buf.put_u16(*frame_id);
                buf.put_u8(*base_chunk);
                buf.put_u32(*received_mask);
            }
            InnerPacket::Control(msg) => {
                buf.put_u8(KIND_CONTROL);
                buf.put_u8(msg.to_byte());
            }
            InnerPacket::ChatMessage { msg_id, text } => {
                assert!(
                    text.len() <= MAX_CHAT_TEXT_BYTES,
                    "chat message exceeds {MAX_CHAT_TEXT_BYTES} bytes"
                );
                buf.put_u8(KIND_CHAT_MSG);
                buf.put_u32(*msg_id);
                buf.put_slice(text.as_bytes());
            }
            InnerPacket::ChatAck { msg_id } => {
                buf.put_u8(KIND_CHAT_ACK);
                buf.put_u32(*msg_id);
            }
        }
        buf.freeze()
    }

    pub fn decode(mut buf: &[u8]) -> Result<Self, String> {
        if buf.is_empty() {
            return Err("empty inner packet".into());
        }
        let header = buf.get_u8();
        match header & KIND_MASK {
            KIND_MEDIA => Ok(InnerPacket::Media(MediaDatagram::decode_with_header(header, buf)?)),
            KIND_KEYFRAME_CHUNK => {
                if buf.len() < 4 {
                    return Err("truncated keyframe chunk header".into());
                }
                let frame_id = buf.get_u16();
                let chunk_idx = buf.get_u8();
                let chunk_total = buf.get_u8();
                if chunk_total == 0
                    || chunk_idx >= chunk_total
                    || chunk_total as usize > MAX_KEYFRAME_CHUNKS
                {
                    return Err("invalid keyframe chunk index/total".into());
                }
                Ok(InnerPacket::KeyframeChunk(VideoChunk {
                    frame_id,
                    chunk_idx,
                    chunk_total,
                    data: buf.to_vec(),
                }))
            }
            KIND_KEYFRAME_ACK => {
                if buf.len() < 6 {
                    return Err("truncated keyframe ack".into());
                }
                let frame_id = buf.get_u16();
                let received_mask = buf.get_u32();
                Ok(InnerPacket::KeyframeAck {
                    frame_id,
                    received_mask,
                })
            }
            KIND_CONTROL => match header {
                KIND_CONTROL => {
                    if buf.is_empty() {
                        return Err("truncated control message".into());
                    }
                    Ok(InnerPacket::Control(ControlMsg::from_byte(buf.get_u8())?))
                }
                KIND_CHAT_MSG => {
                    if buf.len() < 4 {
                        return Err("truncated chat message header".into());
                    }
                    let msg_id = buf.get_u32();
                    if buf.len() > MAX_CHAT_TEXT_BYTES {
                        return Err("chat message exceeds maximum length".into());
                    }
                    let text = String::from_utf8(buf.to_vec())
                        .map_err(|_| "invalid utf-8 in chat message".to_string())?;
                    Ok(InnerPacket::ChatMessage { msg_id, text })
                }
                KIND_CHAT_ACK => {
                    if buf.len() != 4 {
                        return Err("invalid chat ack length".into());
                    }
                    let msg_id = buf.get_u32();
                    Ok(InnerPacket::ChatAck { msg_id })
                }
                KIND_KEYFRAME_ACK_EXT => {
                    if buf.len() != 7 {
                        return Err("invalid extended keyframe ack length".into());
                    }
                    let frame_id = buf.get_u16();
                    let base_chunk = buf.get_u8();
                    let received_mask = buf.get_u32();
                    Ok(InnerPacket::KeyframeAckWindow {
                        frame_id,
                        base_chunk,
                        received_mask,
                    })
                }
                other => Err(format!("unknown control/chat header: 0x{other:02x}")),
            },
            other => Err(format!("unknown inner packet kind: 0x{other:02x}")),
        }
    }
}

/// Splits an encoded AV2 frame into chunks each at most `max_chunk_bytes` bytes.
/// Returns `None` if the frame would exceed `MAX_KEYFRAME_CHUNKS` (255) chunks.
pub fn try_chunk_frame(
    frame_id: u16,
    payload: &[u8],
    max_chunk_bytes: usize,
) -> Option<Vec<VideoChunk>> {
    assert!(max_chunk_bytes > 0, "max_chunk_bytes must be > 0");
    if payload.is_empty() {
        return Some(Vec::new());
    }
    let total = payload.len().div_ceil(max_chunk_bytes);
    if total > MAX_KEYFRAME_CHUNKS {
        return None;
    }
    Some(
        payload
            .chunks(max_chunk_bytes)
            .enumerate()
            .map(|(idx, slice)| VideoChunk {
                frame_id,
                chunk_idx: idx as u8,
                chunk_total: total as u8,
                data: slice.to_vec(),
            })
            .collect(),
    )
}

/// Splits an encoded AV2 frame into chunks each at most `max_chunk_bytes` bytes.
#[cfg(test)]
pub fn chunk_p_frame(frame_id: u16, payload: &[u8], max_chunk_bytes: usize) -> Vec<VideoChunk> {
    try_chunk_frame(frame_id, payload, max_chunk_bytes).expect("frame exceeds 255 chunks")
}

/// Accumulates ARQ-protected keyframe chunks (up to 255) and produces either a 32-bit
/// ACK mask (for `chunk_total <= 32`) or a sliding 32-bit ACK window (for `chunk_total > 32`).
pub struct KeyframeReassembler {
    frame_id: Option<u16>,
    total: u8,
    received: [u64; 4],
    chunks: Vec<Option<Vec<u8>>>,
    last_completed_id: Option<u16>,
}

impl KeyframeReassembler {
    pub fn new() -> Self {
        Self {
            frame_id: None,
            total: 0,
            received: [0; 4],
            chunks: Vec::new(),
            last_completed_id: None,
        }
    }

    #[inline]
    fn get_bit(&self, idx: u8) -> bool {
        let word = (idx / 64) as usize;
        let bit = idx % 64;
        (self.received[word] & (1u64 << bit)) != 0
    }

    #[inline]
    fn set_bit(&mut self, idx: u8) {
        let word = (idx / 64) as usize;
        let bit = idx % 64;
        self.received[word] |= 1u64 << bit;
    }

    fn is_complete(&self) -> bool {
        for i in 0..self.total {
            if !self.get_bit(i) {
                return false;
            }
        }
        self.total > 0
    }

    fn ack_window_at(&self, base_chunk: u8) -> u32 {
        let mut mask = 0u32;
        for b in 0..32u8 {
            let idx = base_chunk.saturating_add(b);
            if idx >= self.total {
                break;
            }
            if base_chunk as usize + b as usize >= self.total as usize {
                break;
            }
            if self.get_bit(idx) {
                mask |= 1u32 << b;
            }
        }
        mask
    }

    /// Returns `(received_mask_for_ack, Option<complete_keyframe_bytes>)` for <= 32 chunks.
    #[cfg(test)]
    pub fn push(&mut self, chunk: VideoChunk) -> (u32, Option<Vec<u8>>) {
        let (_, mask, _, frame) = self.push_wide(chunk);
        (mask, frame)
    }

    /// Returns `(base_chunk, window_mask, is_wide, Option<complete_keyframe_bytes>)`.
    /// When `is_wide` is true and the keyframe is complete, returns `(255, u32::MAX, true, Some(bytes))`.
    pub fn push_wide(&mut self, chunk: VideoChunk) -> (u8, u32, bool, Option<Vec<u8>>) {
        let is_wide = chunk.chunk_total > 32;
        if chunk.chunk_total == 0
            || chunk.chunk_idx >= chunk.chunk_total
            || chunk.chunk_total as usize > MAX_KEYFRAME_CHUNKS
        {
            return (0, 0, is_wide, None);
        }

        // Duplicate chunk of an already-completed keyframe: re-ACK full completion.
        if self.last_completed_id == Some(chunk.frame_id) {
            return if is_wide {
                (255, u32::MAX, true, None)
            } else {
                (0, full_chunk_mask(chunk.chunk_total), false, None)
            };
        }

        // Ignore older keyframes than the last completed one.
        if let Some(last) = self.last_completed_id
            && (chunk.frame_id.wrapping_sub(last) as i16) < 0
        {
            return (0, 0, is_wide, None);
        }

        if self.frame_id != Some(chunk.frame_id) || self.total != chunk.chunk_total {
            self.frame_id = Some(chunk.frame_id);
            self.total = chunk.chunk_total;
            self.received = [0; 4];
            self.chunks = vec![None; chunk.chunk_total as usize];
        }

        if !self.get_bit(chunk.chunk_idx) {
            self.set_bit(chunk.chunk_idx);
            self.chunks[chunk.chunk_idx as usize] = Some(chunk.data);
        }

        if self.is_complete() {
            let total_len: usize = self
                .chunks
                .iter()
                .filter_map(|c| c.as_ref().map(Vec::len))
                .sum();
            let mut out = Vec::with_capacity(total_len);
            for part in self.chunks.drain(..).flatten() {
                out.extend_from_slice(&part);
            }
            let total = self.total;
            self.last_completed_id = Some(chunk.frame_id);
            self.frame_id = None;
            self.total = 0;
            self.received = [0; 4];
            if is_wide {
                (255, u32::MAX, true, Some(out))
            } else {
                (0, full_chunk_mask(total), false, Some(out))
            }
        } else if is_wide {
            let base = (chunk.chunk_idx / 32) * 32;
            (base, self.ack_window_at(base), true, None)
        } else {
            (0, self.received[0] as u32, false, None)
        }
    }
}

impl Default for KeyframeReassembler {
    fn default() -> Self {
        Self::new()
    }
}

pub fn full_chunk_mask(chunk_total: u8) -> u32 {
    if chunk_total >= 32 {
        u32::MAX
    } else {
        (1u32 << chunk_total) - 1
    }
}

/// Outcome of feeding one P-frame `VideoChunk` into [`VideoReassembler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReassembleEvent {
    Incomplete,
    FrameComplete { frame_id: u16, data: Vec<u8> },
    FrameDroppedNeedKeyframe,
}

struct PendingFrame {
    frame_id: u16,
    total: u8,
    received: usize,
    chunks: Vec<Option<Vec<u8>>>,
}

/// Reassembles unreliable P-frame chunks and tracks whether the prediction chain is broken.
pub struct VideoReassembler {
    pending: Option<PendingFrame>,
    last_complete_frame_id: Option<u16>,
    awaiting_keyframe: bool,
}

impl VideoReassembler {
    pub fn new() -> Self {
        Self {
            pending: None,
            last_complete_frame_id: None,
            awaiting_keyframe: true,
        }
    }

    pub fn is_awaiting_keyframe(&self) -> bool {
        self.awaiting_keyframe
    }

    /// Marks the prediction chain broken so callers request a recovery keyframe.
    pub fn mark_need_keyframe(&mut self) {
        self.pending = None;
        self.awaiting_keyframe = true;
    }

    /// Resets the prediction chain when a complete keyframe (I-frame) arrives.
    pub fn on_keyframe_received(&mut self, frame_id: u16) {
        self.pending = None;
        self.last_complete_frame_id = Some(frame_id);
        self.awaiting_keyframe = false;
    }

    pub fn push(&mut self, chunk: VideoChunk) -> ReassembleEvent {
        if chunk.chunk_total == 0 || chunk.chunk_idx >= chunk.chunk_total {
            self.pending = None;
            self.awaiting_keyframe = true;
            return ReassembleEvent::FrameDroppedNeedKeyframe;
        }

        if self.awaiting_keyframe {
            return ReassembleEvent::Incomplete;
        }

        if let Some(last) = self.last_complete_frame_id {
            let delta = chunk.frame_id.wrapping_sub(last) as i16;
            if delta <= 0 {
                return ReassembleEvent::Incomplete;
            }
            if delta > 1 && self.pending.as_ref().map(|p| p.frame_id) != Some(chunk.frame_id) {
                self.pending = None;
                self.awaiting_keyframe = true;
                return ReassembleEvent::FrameDroppedNeedKeyframe;
            }
        }

        let need_new = match &self.pending {
            Some(p) if p.frame_id == chunk.frame_id => {
                if p.total != chunk.chunk_total {
                    self.pending = None;
                    self.awaiting_keyframe = true;
                    return ReassembleEvent::FrameDroppedNeedKeyframe;
                }
                false
            }
            Some(_) => {
                self.pending = None;
                self.awaiting_keyframe = true;
                return ReassembleEvent::FrameDroppedNeedKeyframe;
            }
            None => true,
        };

        if need_new {
            self.pending = Some(PendingFrame {
                frame_id: chunk.frame_id,
                total: chunk.chunk_total,
                received: 0,
                chunks: vec![None; chunk.chunk_total as usize],
            });
        }

        let pending = self.pending.as_mut().unwrap();
        let slot = &mut pending.chunks[chunk.chunk_idx as usize];
        if slot.is_none() {
            *slot = Some(chunk.data);
            pending.received += 1;
        }

        if pending.received == pending.total as usize {
            let done = self.pending.take().unwrap();
            let total_len: usize = done
                .chunks
                .iter()
                .filter_map(|c| c.as_ref().map(Vec::len))
                .sum();
            let mut out = Vec::with_capacity(total_len);
            for part in done.chunks.into_iter().flatten() {
                out.extend_from_slice(&part);
            }
            self.last_complete_frame_id = Some(done.frame_id);
            ReassembleEvent::FrameComplete {
                frame_id: done.frame_id,
                data: out,
            }
        } else {
            ReassembleEvent::Incomplete
        }
    }
}

impl Default for VideoReassembler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inner_packet_roundtrip_variants() {
        let audio_only = MediaDatagram {
            seq: 1,
            audio: Some(vec![10, 20, 30]),
            video_chunk: None,
            video_is_keyframe: false,
            keyframe_ack: None,
        };
        let audio_only_enc = InnerPacket::Media(audio_only.clone()).encode();
        assert_eq!(audio_only_enc.len(), 3 + 3);
        assert_eq!(audio_only.encoded_len(), audio_only_enc.len());

        // Audio-only packets omit audio_len and may exceed 255 bytes on VBR spikes.
        let large_audio_only = InnerPacket::Media(MediaDatagram {
            seq: 2,
            audio: Some(vec![0x42; 280]),
            video_chunk: None,
            video_is_keyframe: false,
            keyframe_ack: None,
        });
        let large_enc = large_audio_only.encode();
        assert_eq!(large_enc.len(), 3 + 280);
        assert_eq!(InnerPacket::decode(&large_enc).expect("decode large audio"), large_audio_only);

        let video_only = MediaDatagram {
            seq: 0,
            audio: None,
            video_chunk: Some(VideoChunk {
                frame_id: 99,
                chunk_idx: 0,
                chunk_total: 1,
                data: vec![1, 2, 3, 4, 5],
            }),
            video_is_keyframe: false,
            keyframe_ack: None,
        };
        let video_only_enc = InnerPacket::Media(video_only.clone()).encode();
        assert_eq!(video_only_enc.len(), 4 + 5);
        assert_eq!(video_only.encoded_len(), video_only_enc.len());

        let cases = [
            InnerPacket::Media(audio_only),
            InnerPacket::Media(video_only),
            InnerPacket::Media(MediaDatagram {
                seq: 65535,
                audio: Some(vec![0x55; 55]),
                video_chunk: Some(VideoChunk {
                    frame_id: 42,
                    chunk_idx: 1,
                    chunk_total: 3,
                    data: vec![0xde, 0xad, 0xbe, 0xef],
                }),
                video_is_keyframe: false,
                keyframe_ack: None,
            }),
            InnerPacket::Media(MediaDatagram {
                seq: 12,
                audio: Some(vec![0x33; 60]),
                video_chunk: Some(VideoChunk {
                    frame_id: 7,
                    chunk_idx: 2,
                    chunk_total: 4,
                    data: vec![0xaa; 30],
                }),
                video_is_keyframe: true,
                keyframe_ack: Some((6, 0b1111)),
            }),
            InnerPacket::Media(MediaDatagram {
                seq: 0,
                audio: None,
                video_chunk: Some(VideoChunk {
                    frame_id: 8,
                    chunk_idx: 17,
                    chunk_total: 20,
                    data: vec![0x77; 12],
                }),
                video_is_keyframe: true,
                keyframe_ack: None,
            }),
            InnerPacket::KeyframeChunk(VideoChunk {
                frame_id: 7,
                chunk_idx: 0,
                chunk_total: 4,
                data: vec![0xaa; 50],
            }),
            InnerPacket::KeyframeAck {
                frame_id: 7,
                received_mask: 0b0101,
            },
            InnerPacket::Control(ControlMsg::Hello),
            InnerPacket::Control(ControlMsg::RequestKeyframe),
            InnerPacket::Control(ControlMsg::Bye),
            InnerPacket::Control(ControlMsg::CameraOff),
            InnerPacket::Control(ControlMsg::MicMuted),
            InnerPacket::Control(ControlMsg::MicUnmuted),
        ];

        for original in cases {
            let encoded = original.encode();
            let decoded = InnerPacket::decode(&encoded).expect("decode");
            assert_eq!(decoded, original);
        }
    }

    #[test]
    fn keyframe_reassembler_out_of_order_and_dup() {
        let mut kr = KeyframeReassembler::new();
        let payload: Vec<u8> = (0..900).map(|i| (i % 251) as u8).collect();
        let chunks = chunk_p_frame(5, &payload, 340);
        assert_eq!(chunks.len(), 3);

        // Arrive out of order: 2, 0, dup 0, 1
        assert_eq!(kr.push(chunks[2].clone()), (0b100, None));
        assert_eq!(kr.push(chunks[0].clone()), (0b101, None));
        assert_eq!(kr.push(chunks[0].clone()), (0b101, None));
        let (mask, complete) = kr.push(chunks[1].clone());
        assert_eq!(mask, 0b111);
        assert_eq!(complete, Some(payload));

        // Duplicate chunk after completion re-ACKs full mask without re-emitting frame.
        assert_eq!(kr.push(chunks[1].clone()), (0b111, None));
    }

    #[test]
    fn p_frame_chunk_reassemble_and_drop_recovery() {
        let mut reasm = VideoReassembler::new();
        reasm.on_keyframe_received(10);

        let payload: Vec<u8> = (0..1000).map(|i| (i % 251) as u8).collect();
        let chunks = chunk_p_frame(11, &payload, 300);
        assert_eq!(chunks.len(), 4);

        for chunk in &chunks[..3] {
            assert_eq!(reasm.push(chunk.clone()), ReassembleEvent::Incomplete);
        }
        assert_eq!(
            reasm.push(chunks[3].clone()),
            ReassembleEvent::FrameComplete {
                frame_id: 11,
                data: payload
            }
        );

        let c12 = chunk_p_frame(12, &[1u8; 500], 300);
        let c13 = chunk_p_frame(13, &[2u8; 200], 300);
        assert_eq!(reasm.push(c12[0].clone()), ReassembleEvent::Incomplete);
        assert_eq!(
            reasm.push(c13[0].clone()),
            ReassembleEvent::FrameDroppedNeedKeyframe
        );
        assert!(reasm.is_awaiting_keyframe());

        assert_eq!(reasm.push(c13[0].clone()), ReassembleEvent::Incomplete);
        reasm.on_keyframe_received(14);
        assert!(!reasm.is_awaiting_keyframe());
        let c15 = chunk_p_frame(15, &[3u8; 100], 300);
        assert_eq!(
            reasm.push(c15[0].clone()),
            ReassembleEvent::FrameComplete {
                frame_id: 15,
                data: vec![3u8; 100]
            }
        );
    }

    #[test]
    fn chat_packet_roundtrip_and_errors() {
        let cases = [
            InnerPacket::ChatMessage {
                msg_id: 1,
                text: "hello dialup".into(),
            },
            InnerPacket::ChatMessage {
                msg_id: 42,
                text: "héllo 🌍 通信".into(),
            },
            InnerPacket::ChatMessage {
                msg_id: u32::MAX,
                text: "a".repeat(MAX_CHAT_TEXT_BYTES),
            },
            InnerPacket::ChatAck { msg_id: 0x1234_5678 },
        ];
        for original in cases {
            let encoded = original.encode();
            assert!(encoded.len() <= MAX_DATAGRAM_PAYLOAD);
            let decoded = InnerPacket::decode(&encoded).expect("decode chat packet");
            assert_eq!(decoded, original);
        }

        // Oversized chat payload (> MAX_CHAT_TEXT_BYTES)
        let mut oversized = vec![KIND_CHAT_MSG, 0, 0, 0, 1];
        oversized.extend(std::iter::repeat_n(b'x', MAX_CHAT_TEXT_BYTES + 1));
        assert!(InnerPacket::decode(&oversized).is_err());

        // Truncated ChatMessage header
        assert!(InnerPacket::decode(&[KIND_CHAT_MSG, 0, 1, 2]).is_err());

        // Truncated / trailing bytes on ChatAck
        assert!(InnerPacket::decode(&[KIND_CHAT_ACK, 0, 1, 2]).is_err());
        assert!(InnerPacket::decode(&[KIND_CHAT_ACK, 0, 1, 2, 3, 4]).is_err());

        // Invalid UTF-8 in ChatMessage
        assert!(InnerPacket::decode(&[KIND_CHAT_MSG, 0, 0, 0, 7, 0xff, 0xfe]).is_err());

        // Unknown control/chat header sharing KIND_CONTROL low bits
        assert!(InnerPacket::decode(&[0x0f, 0x00]).is_err());
    }

    #[test]
    fn keyframe_ack_window_roundtrip_and_wide_reassembly() {
        let pkt = InnerPacket::KeyframeAckWindow {
            frame_id: 1234,
            base_chunk: 32,
            received_mask: 0b1010_0101,
        };
        let enc = pkt.encode();
        assert_eq!(enc.len(), 8);
        assert_eq!(InnerPacket::decode(&enc).expect("decode ack window"), pkt);

        let complete_pkt = InnerPacket::KeyframeAckWindow {
            frame_id: 1234,
            base_chunk: 255,
            received_mask: u32::MAX,
        };
        assert_eq!(
            InnerPacket::decode(&complete_pkt.encode()).expect("decode complete ack window"),
            complete_pkt
        );

        let mut kr = KeyframeReassembler::new();
        let payload: Vec<u8> = (0..4000).map(|i| (i % 251) as u8).collect();
        let chunks = chunk_p_frame(99, &payload, 100);
        assert_eq!(chunks.len(), 40);

        // Push in reverse order to test out-of-order across the 32-chunk boundary.
        let mut assembled = None;
        for (i, chunk) in chunks.iter().rev().enumerate() {
            let (base, mask, is_wide, frame) = kr.push_wide(chunk.clone());
            assert!(is_wide);
            if i == chunks.len() - 1 {
                assert_eq!(base, 255);
                assert_eq!(mask, u32::MAX);
                assembled = frame;
            } else {
                assert!(frame.is_none());
                assert!(base == 0 || base == 32);
                assert_ne!(mask, 0);
            }
        }
        assert_eq!(assembled, Some(payload));

        // Duplicate chunk after completion re-ACKs full completion.
        let (base, mask, is_wide, frame) = kr.push_wide(chunks[5].clone());
        assert!(is_wide);
        assert_eq!(base, 255);
        assert_eq!(mask, u32::MAX);
        assert!(frame.is_none());
    }

    #[test]
    fn try_chunk_frame_rejects_oversized_and_mark_need_keyframe_resets() {
        let oversized = vec![0u8; 256 * 100];
        assert!(try_chunk_frame(1, &oversized, 100).is_none());
        let ok = vec![0u8; 255 * 100];
        assert_eq!(try_chunk_frame(1, &ok, 100).unwrap().len(), 255);

        let mut reasm = VideoReassembler::new();
        reasm.on_keyframe_received(1);
        assert!(!reasm.is_awaiting_keyframe());
        reasm.mark_need_keyframe();
        assert!(reasm.is_awaiting_keyframe());
        reasm.on_keyframe_received(2);
        assert!(!reasm.is_awaiting_keyframe());
    }
}
