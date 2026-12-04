#include "stem/signal.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/fft.h"

using namespace keel;

namespace stem::signal {

namespace {

[[nodiscard]] constexpr bool to_fft_dct_kind(DctType type, keel::fft::DctKind& out_kind) noexcept {
    switch (type) {
    case DctType::Type1:
        out_kind = keel::fft::DctKind::Type1;
        return true;
    case DctType::Type2:
        out_kind = keel::fft::DctKind::Type2;
        return true;
    case DctType::Type3:
        out_kind = keel::fft::DctKind::Type3;
        return true;
    case DctType::Type4:
        out_kind = keel::fft::DctKind::Type4;
        return true;
    default:
        return false;
    }
}

template <typename T>
Error dct_dispatch(ArrayRef<T> x, DctType type, bool inverse, MutArrayRef<T> out,
                   Allocator* alloc) {
    const usize n = x.size();
    if (out.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    keel::fft::DctKind kind = keel::fft::DctKind::Type2;
    if (!to_fft_dct_kind(type, kind)) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) {
        return Error::ok();
    }

    MutArrayRef<T> dst = out.slice(0, n);
    const bool partial_overlap =
        (x.data() != dst.data()) && (dst.data() < x.data() + n) && (x.data() < dst.data() + n);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> tmp(scratch.allocator());
    ArrayRef<T> src = x;
    if (partial_overlap) {
        tmp = Array<T>::from(x, scratch.allocator());
        src = tmp.as_ref();
    }

    return inverse ? keel::fft::idct_1d(src, dst, kind, scratch.arena())
                   : keel::fft::dct_1d(src, dst, kind, scratch.arena());
}

} // namespace

Error dct(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc) {
    return dct_dispatch<f64>(x, DctType::Type2, false, out, alloc);
}

Error dct(ArrayRef<f64> x, DctType type, MutArrayRef<f64> out, Allocator* alloc) {
    return dct_dispatch<f64>(x, type, false, out, alloc);
}

Error idct(ArrayRef<f64> x, MutArrayRef<f64> out, Allocator* alloc) {
    return dct_dispatch<f64>(x, DctType::Type2, true, out, alloc);
}

Error idct(ArrayRef<f64> x, DctType type, MutArrayRef<f64> out, Allocator* alloc) {
    return dct_dispatch<f64>(x, type, true, out, alloc);
}

Error dct(ArrayRef<f32> x, MutArrayRef<f32> out, Allocator* alloc) {
    return dct_dispatch<f32>(x, DctType::Type2, false, out, alloc);
}

Error dct(ArrayRef<f32> x, DctType type, MutArrayRef<f32> out, Allocator* alloc) {
    return dct_dispatch<f32>(x, type, false, out, alloc);
}

Error idct(ArrayRef<f32> x, MutArrayRef<f32> out, Allocator* alloc) {
    return dct_dispatch<f32>(x, DctType::Type2, true, out, alloc);
}

Error idct(ArrayRef<f32> x, DctType type, MutArrayRef<f32> out, Allocator* alloc) {
    return dct_dispatch<f32>(x, type, true, out, alloc);
}

} // namespace stem::signal
