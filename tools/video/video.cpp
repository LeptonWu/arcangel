#include "video.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libswscale/swscale.h>
}

namespace {
struct Input {
    const uint8_t *data;
    int64_t size, pos = 0;
};

int read_bytes(void *opaque, uint8_t *dst, int count) {
    auto &in = *static_cast<Input *>(opaque);
    int n = std::min<int64_t>(count, in.size - in.pos);
    if (!n) return AVERROR_EOF;
    std::memcpy(dst, in.data + in.pos, n);
    in.pos += n;
    return n;
}

int64_t seek(void *opaque, int64_t offset, int whence) {
    auto &in = *static_cast<Input *>(opaque);
    whence &= ~AVSEEK_FORCE;
    if (whence == AVSEEK_SIZE) return in.size;
    int64_t base = whence == SEEK_SET ? 0 : whence == SEEK_CUR ? in.pos : whence == SEEK_END ? in.size : -1;
    if (base < 0 || offset < -base || offset > in.size - base) return AVERROR(EINVAL);
    return in.pos = base + offset;
}

int deny_open(AVFormatContext *, AVIOContext **, const char *, int, AVDictionary **) {
    return AVERROR(EACCES);
}

struct Decoder {
    AVFormatContext *fmt = avformat_alloc_context();
    AVIOContext *io = nullptr;
    AVCodecContext *codec = nullptr;
    AVPacket *packet = av_packet_alloc();
    AVFrame *frame = av_frame_alloc(), *prev = av_frame_alloc();
    SwsContext *scale = nullptr;
    std::vector<uint8_t> rgb, rotated;
    int w = 0, h = 0, rotation = 0, samples = 0;
    int sample_limit = 0, grid_budget = 0;

    void plan(int64_t length, int64_t source_frames, int budget, int available) {
        // At most 2 FPS. Once full-resolution grids would exhaust the
        // budget, grow temporal coverage with sqrt(duration) and shrink
        // spatial area correspondingly. Keep ~128 tokens per long-clip grid.
        constexpr int overhead = 16; // timestamp and vision markers per group
        int max_groups = std::min({768, std::max(2, budget / 128), std::max(2, available / (128 + overhead))});
        int wanted = length ? int((length + 499999) / 500000) : 32;
        // A smaller source can retain more frames at its native resolution.
        int64_t native = ((int64_t(frame->width) + 16) / 32) * ((int64_t(frame->height) + 16) / 32);
        int cost = int(std::clamp<int64_t>(native, 128, 1024));
        int full = std::max(1, std::min(budget / cost, available / (cost + overhead)));
        int groups = (wanted + 1) / 2;
        if (groups > full) groups = int(std::ceil(std::sqrt(double(groups) * full)));
        sample_limit = std::min(wanted, 2 * std::min(groups, max_groups));
        if (length && source_frames > 0 && source_frames < sample_limit)
            sample_limit = int(source_frames);
        // Exactly two samples get distinct grids in the Python prompt.
        groups = sample_limit == 2 ? 2 : (sample_limit + 1) / 2;
        grid_budget = std::min({1024, budget / groups, available / groups - overhead});
        if (grid_budget < 9) throw "insufficient context for video";
    }

    ~Decoder() {
        sws_freeContext(scale);
        av_frame_free(&frame);
        av_frame_free(&prev);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        avformat_close_input(&fmt);
        if (io) av_freep(&io->buffer);
        avio_context_free(&io);
    }

    void setup(AVStream *stream) {
        auto *par = stream->codecpar;
#if LIBAVFORMAT_VERSION_MAJOR >= 61
        auto *side = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
        auto *matrix = side && side->size >= 36 ? side->data : nullptr;
#else
        size_t len = 0;
        auto *matrix = av_stream_get_side_data(stream, AV_PKT_DATA_DISPLAYMATRIX, &len);
        if (len < 36) matrix = nullptr;
#endif
        if (matrix) {
            double angle = av_display_rotation_get(reinterpret_cast<const int32_t *>(matrix));
            if (std::isfinite(angle)) rotation = (4 - std::lround(angle / 90)) % 4;
        }
        auto *decoder = avcodec_find_decoder(par->codec_id);
        if (!decoder || !(codec = avcodec_alloc_context3(decoder)) ||
            avcodec_parameters_to_context(codec, par) < 0) throw "unsupported video codec";
        codec->thread_count = 2;
        codec->max_pixels = 16777216;
        codec->pkt_timebase = stream->time_base;
        codec->err_recognition = AV_EF_EXPLODE;
        if (avcodec_open2(codec, decoder, nullptr) < 0) throw "cannot open video codec";
    }

    void emit(ink_video_frame output, void *user, int64_t sample_us) {
        if (samples >= sample_limit) throw "too many video samples";
        if (!scale) {
            // Fit the source aspect ratio on a 32-pixel grid without
            // upscaling a small clip just to spend its token allowance.
            double ratio = std::min({1., 2048. / std::max(prev->width, prev->height),
                                     32. * std::sqrt(double(grid_budget) / prev->width / prev->height)});
            auto dim = [&](int n) { return std::max(3, int(std::round(n * ratio / 32))); };
            int cols = dim(prev->width), rows = dim(prev->height);
            while (cols * rows > grid_budget) {
                if (rows == 3 || (cols > 3 && cols * int64_t(prev->height) >= rows * int64_t(prev->width)))
                    --cols;
                else --rows;
            }
            w = 32 * cols;
            h = 32 * rows;
            scale = sws_getContext(prev->width, prev->height, AVPixelFormat(prev->format),
                                   w, h, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr, nullptr, nullptr);
            if (!scale) throw "cannot scale video";
            rgb.resize(w * h * 3);
            if (rotation) rotated.resize(rgb.size());
        }
        uint8_t *dst[] = {rgb.data(), nullptr, nullptr, nullptr};
        int stride[] = {w * 3, 0, 0, 0};
        if (sws_scale(scale, prev->data, prev->linesize, 0, prev->height, dst, stride) != h)
            throw "invalid video frame";
        if (rotation) {
            for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
                int i = y * w + x;
                int j = rotation == 1 ? x * h + h - y - 1 :
                        rotation == 2 ? w * h - i - 1 : (w - x - 1) * h + y;
                std::memcpy(rotated.data() + j * 3, rgb.data() + i * 3, 3);
            }
        }
        if (output(user, rotation ? rotated.data() : rgb.data(), rotation % 2 ? h : w, rotation % 2 ? w : h, sample_us))
            throw "video decode cancelled";
        ++samples;
    }

    void run(Input &in, int budget, int available, ink_video_frame output, ink_video_cancel cancel, void *user) {
        if (!fmt || !frame || !prev || !packet) throw "cannot allocate video decoder";
        auto *buf = static_cast<uint8_t *>(av_malloc(32768));
        if (!buf) throw "cannot allocate video buffer";
        io = avio_alloc_context(buf, 32768, 0, &in, read_bytes, nullptr, seek);
        if (!io) { av_free(buf); throw "cannot allocate video IO"; }
        fmt->pb = io;
        fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
        fmt->io_open = deny_open;
        fmt->interrupt_callback = {cancel, user};
        fmt->max_streams = 64;
        auto check = [&] { if (cancel && cancel(user)) throw "video decode cancelled"; };
        check();
        auto *mov = av_find_input_format("mov");
        if (!mov || avformat_open_input(&fmt, nullptr, mov, nullptr) < 0) throw "cannot open MP4";
        int index = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (index < 0 || (fmt->streams[index]->disposition & AV_DISPOSITION_ATTACHED_PIC))
            throw "no video track in MP4";
        AVStream *stream = fmt->streams[index];
        setup(stream);
        const AVRational tb = stream->time_base;
        if (tb.num <= 0 || tb.den <= 0) throw "invalid video time base";
        constexpr int64_t limit = 3600LL * AV_TIME_BASE;
        const int64_t length = stream->duration > 0 ? av_rescale_q(stream->duration, tb, AV_TIME_BASE_Q) : 0;
        if (length < 0 || length > limit) throw "video exceeds one hour";
        auto target = [&](int i) -> int64_t {
            if (length > sample_limit * 500000LL && sample_limit > 1)
                return av_rescale(i, length - 500000, sample_limit - 1);
            return i * 500000LL;
        };
        auto sample_until = [&](int64_t time) {
            if (time < 0 || time > limit) throw "invalid video duration";
            if (!length && time > 16 * AV_TIME_BASE) throw "long MP4 requires duration metadata";
            while (samples < sample_limit && target(samples) < time) emit(output, user, target(samples));
        };
        int64_t origin = 0, last = 0;
        int frames = 0, packets = 0;
        int next_seek = 0;
        bool preroll = false;
        for (;;) {
            check();
            // Seek only for sparse sampling. Decoding through nearby
            // targets is cheaper than repeatedly seeking into the same GOP.
            if (frames && samples < sample_limit && samples >= next_seek &&
                target(samples) - av_rescale_q(last, tb, AV_TIME_BASE_Q) > 2 * AV_TIME_BASE) {
                next_seek = samples + 1;
                int64_t goal = av_rescale_q(target(samples), AV_TIME_BASE_Q, tb);
                int idx = av_index_search_timestamp(stream, av_sat_add64(origin, goal), AVSEEK_FLAG_BACKWARD);
                auto *entry = idx < 0 ? nullptr : avformat_index_get_entry(stream, idx);
                if (entry && entry->timestamp > av_sat_add64(origin, last) &&
                    (entry->flags & AVINDEX_KEYFRAME)) {
                    if (av_seek_frame(fmt, index, av_sat_add64(origin, goal), AVSEEK_FLAG_BACKWARD) < 0)
                        throw "cannot seek MP4";
                    avcodec_flush_buffers(codec);
                    preroll = true;
                }
            }
            if (++packets > 131072) throw "too many MP4 packets";
            int rc = av_read_frame(fmt, packet);
            bool eof = rc == AVERROR_EOF;
            if (!eof && rc < 0) throw "invalid MP4 packet";
            if (!eof && packet->stream_index != index) { av_packet_unref(packet); continue; }
            rc = avcodec_send_packet(codec, eof ? nullptr : packet);
            av_packet_unref(packet);
            if (rc < 0) throw "cannot decode video packet";
            while ((rc = avcodec_receive_frame(codec, frame)) == 0) {
                check();
                if (++frames > 65536 || frame->decode_error_flags) throw "invalid or excessive video frames";
                int64_t pts = frame->best_effort_timestamp;
                if (pts == AV_NOPTS_VALUE) throw "missing video timestamp";
                if (frames == 1) {
                    // Some codecs only publish dimensions on the first decoded frame.
                    plan(length, stream->nb_frames, budget, available);
                    origin = pts;
                }
                int64_t time = av_sat_sub64(pts, origin);
                // MP4 keyframe indexes use DTS. With B-frames the seek
                // can restart before the last displayed PTS.
                if (preroll && time <= last) {
                    av_frame_unref(frame);
                    continue;
                }
                preroll = false;
                if (time < last) throw "invalid video timestamps";
                if (frames > 1 && (frame->width != prev->width || frame->height != prev->height ||
                                   frame->format != prev->format)) throw "video resolution or format changed";
                // Sample the frame displayed at t=0, 0.5, ... even for variable frame rates.
                sample_until(av_rescale_q(time, tb, AV_TIME_BASE_Q));
                if (samples == sample_limit && length) return;
                av_frame_unref(prev);
                av_frame_move_ref(prev, frame);
                last = time;
            }
            if (rc != AVERROR(EAGAIN) && rc != AVERROR_EOF) throw "cannot decode MP4";
            if (eof) break;
        }
        if (!frames) throw "empty video";
#if LIBAVUTIL_VERSION_MAJOR >= 58
        int64_t duration = prev->duration;
#else
        int64_t duration = prev->pkt_duration;
#endif
        int64_t end = stream->duration > last ? stream->duration : av_sat_add64(last, std::max<int64_t>(1, duration));
        sample_until(av_rescale_q(end, tb, AV_TIME_BASE_Q));
    }
};
} // namespace

int ink_video_decode_budget(const uint8_t *data, size_t size, int budget, int available,
                            ink_video_frame output, ink_video_cancel cancel,
                           void *user, char *error, size_t error_size) {
    const char *message = "video decoder failure";
    try {
        if (!output || !data || size < 8 || size >= 64 * 1024 * 1024 || std::memcmp(data + 4, "ftyp", 4))
            throw "invalid MP4 input";
        if (budget < 18 || budget > 98304 || available < 50)
            throw "invalid video budget or insufficient context";
        Input input{data, int64_t(size)};
        Decoder decoder;
        decoder.run(input, budget, available, output, cancel, user);
        return 0;
    } catch (const char *err) { message = err; }
      catch (...) {}
    if (error && error_size) std::snprintf(error, error_size, "%s", message);
    return -1;
}
