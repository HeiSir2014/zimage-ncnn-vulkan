// Persistent C ABI implementation for zimage-ncnn-vulkan (zimage_c.dll).

#define ZIMAGE_C_API_EXPORTS
#include "c_api.h"

#include "zimage.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#if _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <png.h>
#include <jpeglib.h>
#include <webp/encode.h>

namespace {

std::mutex g_log_mu;
qi_log_cb g_log_cb = nullptr;
void* g_log_user_data = nullptr;

std::mutex g_gpu_mu;
int g_gpu_refcount = 0;

void acquire_gpu_instance()
{
    std::lock_guard<std::mutex> lk(g_gpu_mu);
    if (g_gpu_refcount == 0)
        ncnn::create_gpu_instance();
    g_gpu_refcount++;
}

void release_gpu_instance()
{
    std::lock_guard<std::mutex> lk(g_gpu_mu);
    if (g_gpu_refcount > 0)
    {
        g_gpu_refcount--;
        if (g_gpu_refcount == 0)
            ncnn::destroy_gpu_instance();
    }
}

void emit_log(int32_t level, const char* tag, const char* fmt, ...)
{
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    std::lock_guard<std::mutex> lk(g_log_mu);
    if (g_log_cb)
    {
        g_log_cb(level, tag, buf, g_log_user_data);
    }
    else
    {
        fprintf(stderr, "[zimage:%s] %s\n", tag, buf);
    }
}

path_t utf8_to_path(const char* s)
{
    if (!s || !*s)
        return path_t();
#if _WIN32
    int len = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (len <= 1)
        return path_t();
    std::wstring ws(len - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &ws[0], len);
    return ws;
#else
    return std::string(s);
#endif
}

char* dup_cstr(const std::string& s)
{
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p)
    {
        std::memcpy(p, s.data(), s.size() + 1);
    }
    return p;
}

void write_err(char* buf, size_t buf_size, const std::string& msg)
{
    if (!buf || buf_size == 0)
        return;
    size_t n = msg.size() < buf_size - 1 ? msg.size() : buf_size - 1;
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

double elapsed_ms(const std::chrono::steady_clock::time_point& t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// In-memory PNG encoder (libpng)
void png_mem_write_cb(png_structp png_ptr, png_bytep data, png_size_t length)
{
    auto* out = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(png_ptr));
    out->insert(out->end(), data, data + length);
}

void png_mem_flush_cb(png_structp) {}

bool encode_png_mem(const ncnn::Mat& img, std::vector<uint8_t>& out)
{
    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr)
        return false;
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr)
    {
        png_destroy_write_struct(&png_ptr, nullptr);
        return false;
    }
    if (setjmp(png_jmpbuf(png_ptr)))
    {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        return false;
    }

    out.clear();
    out.reserve((size_t)img.w * img.h * 2);
    png_set_write_fn(png_ptr, &out, png_mem_write_cb, png_mem_flush_cb);
    png_set_IHDR(
        png_ptr, info_ptr, img.w, img.h, 8,
        img.elempack == 4 ? PNG_COLOR_TYPE_RGBA : PNG_COLOR_TYPE_RGB,
        PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
#if _WIN32
    png_set_bgr(png_ptr);
#endif
    png_write_info(png_ptr, info_ptr);

    std::vector<png_bytep> rows(img.h);
    const unsigned char* base = static_cast<const unsigned char*>(img.data);
    for (int y = 0; y < img.h; y++)
    {
        rows[y] = const_cast<png_bytep>(base + (size_t)y * img.w * img.elempack);
    }
    png_write_image(png_ptr, rows.data());
    png_write_end(png_ptr, info_ptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    return !out.empty();
}

bool encode_jpeg_mem(const ncnn::Mat& img, std::vector<uint8_t>& out, int quality = 95)
{
    jpeg_compress_struct cinfo;
    jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);

    unsigned char* mem = nullptr;
    unsigned long mem_size = 0;
    jpeg_mem_dest(&cinfo, &mem, &mem_size);

    cinfo.image_width = img.w;
    cinfo.image_height = img.h;
    cinfo.input_components = 3;
#if _WIN32
    cinfo.in_color_space = JCS_EXT_BGR;
#else
    cinfo.in_color_space = JCS_RGB;
#endif
    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    jpeg_start_compress(&cinfo, TRUE);

    const unsigned char* base = static_cast<const unsigned char*>(img.data);
    while (cinfo.next_scanline < cinfo.image_height)
    {
        JSAMPROW row = const_cast<JSAMPROW>(base + (size_t)cinfo.next_scanline * img.w * img.elempack);
        jpeg_write_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);

    out.clear();
    if (mem && mem_size > 0)
    {
        out.assign(mem, mem + mem_size);
    }
    if (mem)
        free(mem);
    return !out.empty();
}

bool encode_webp_mem(const ncnn::Mat& img, std::vector<uint8_t>& out)
{
    uint8_t* webp_buf = nullptr;
    const uint8_t* src = static_cast<const uint8_t*>(img.data);
    size_t len = 0;
#if _WIN32
    len = WebPEncodeLosslessBGR(src, img.w, img.h, img.w * 3, &webp_buf);
#else
    len = WebPEncodeLosslessRGB(src, img.w, img.h, img.w * 3, &webp_buf);
#endif
    out.clear();
    if (webp_buf && len > 0)
    {
        out.assign(webp_buf, webp_buf + len);
    }
    if (webp_buf)
        WebPFree(webp_buf);
    return !out.empty();
}

} // namespace

struct qi_engine
{
    path_t model_dir;
    std::string model_dir_utf8;
    int gpuid = 0;
    int low_vram = -1;
    int num_threads = 0;
    bool keep_resident = true;
    bool is_turbo = true;
    float default_guidance_scale = 0.f;
    float scheduler_shift = 3.f;
    int default_steps = 9;

    ncnn::Option opt;
    ncnn::Option effective_opt;
    uint32_t heap_budget_mb = 0;

    std::atomic<bool> cancel_requested{false};
    bool models_loaded = false;
    bool te_resident = false;
    bool vae_loaded_tiled = false;

    std::unique_ptr<ZImage::Tokenizer> tokenizer;
    std::unique_ptr<ZImage::TextEncoder> text_encoder;
    std::unique_ptr<ZImage::CapEmbedder> cap_embedder;
    std::unique_ptr<ZImage::ContextRefiner> context_refiner;
    std::unique_ptr<ZImage::TEmbedder> t_embedder;
    std::unique_ptr<ZImage::AllXEmbedder> all_x_embedder;
    std::unique_ptr<ZImage::NoiseRefiner> noise_refiner;
    std::unique_ptr<ZImage::UnifiedRefiner> unified_refiner;
    std::unique_ptr<ZImage::AllFinalLayer> all_final_layer;
    std::unique_ptr<ZImage::VAEDecoder> vae_decoder;

    void unload_all()
    {
        text_encoder.reset();
        cap_embedder.reset();
        context_refiner.reset();
        t_embedder.reset();
        all_x_embedder.reset();
        noise_refiner.reset();
        unified_refiner.reset();
        all_final_layer.reset();
        vae_decoder.reset();
        models_loaded = false;
        te_resident = false;
        emit_log(QI_LOG_INFO, "zimage", "Unloaded all resident Z-Image nets from VRAM/RAM");
    }

    bool ensure_loaded(int width, int height, bool use_vae_tiled)
    {
        if (!tokenizer)
        {
            tokenizer = std::make_unique<ZImage::Tokenizer>(model_dir);
        }

        ncnn::Option run_opt = opt;
        if (low_vram == 1)
        {
            run_opt.use_weights_in_host_memory = true;
        }
        else if (low_vram == 0)
        {
            run_opt.use_weights_in_host_memory = false;
        }
        else if (heap_budget_mb > 0)
        {
            // Q8 DiT (~6.3 GB) + activations (~2.5 GB) needs ~9.5 GB VRAM
            const uint32_t needed_mb = 9000 + (uint32_t)((width * height) / (1024 * 1024)) * 1000;
            if (heap_budget_mb < needed_mb)
                run_opt.use_weights_in_host_memory = true;
        }

        const bool want_te_resident = keep_resident && !run_opt.use_weights_in_host_memory && heap_budget_mb >= 12000;
        effective_opt = run_opt;

        if (!models_loaded)
        {
            auto t0 = std::chrono::steady_clock::now();
            emit_log(QI_LOG_INFO, "zimage", "Loading Z-Image nets (low_vram=%d, te_resident=%d, vram_budget=%u MiB)",
                     run_opt.use_weights_in_host_memory ? 1 : 0, want_te_resident ? 1 : 0, heap_budget_mb);

            cap_embedder = std::make_unique<ZImage::CapEmbedder>();
            cap_embedder->load(model_dir, run_opt);

            context_refiner = std::make_unique<ZImage::ContextRefiner>();
            context_refiner->load(model_dir, run_opt);

            t_embedder = std::make_unique<ZImage::TEmbedder>();
            t_embedder->load(model_dir, run_opt);

            all_x_embedder = std::make_unique<ZImage::AllXEmbedder>();
            all_x_embedder->load(model_dir, run_opt);

            noise_refiner = std::make_unique<ZImage::NoiseRefiner>();
            noise_refiner->load(model_dir, run_opt);

            unified_refiner = std::make_unique<ZImage::UnifiedRefiner>();
            unified_refiner->load(model_dir, run_opt);

            all_final_layer = std::make_unique<ZImage::AllFinalLayer>();
            all_final_layer->load(model_dir, run_opt);

            vae_decoder = std::make_unique<ZImage::VAEDecoder>();
            vae_decoder->load(model_dir, use_vae_tiled, run_opt);
            vae_loaded_tiled = use_vae_tiled;

            if (want_te_resident)
            {
                text_encoder = std::make_unique<ZImage::TextEncoder>();
                text_encoder->load(model_dir, run_opt);
                te_resident = true;
            }
            else
            {
                te_resident = false;
            }

            models_loaded = true;
            emit_log(QI_LOG_INFO, "zimage", "All Z-Image nets loaded in %.0f ms", elapsed_ms(t0));
        }
        else if (vae_decoder && vae_loaded_tiled != use_vae_tiled)
        {
            vae_decoder = std::make_unique<ZImage::VAEDecoder>();
            vae_decoder->load(model_dir, use_vae_tiled, run_opt);
            vae_loaded_tiled = use_vae_tiled;
        }
        return true;
    }
};

extern "C" {

QI_API void qi_set_log_callback(qi_log_cb cb, void* user_data)
{
    std::lock_guard<std::mutex> lk(g_log_mu);
    g_log_cb = cb;
    g_log_user_data = user_data;
}

QI_API qi_engine_t* qi_engine_create(const qi_engine_config_t* config, char* err_buf, size_t err_buf_size)
{
    if (!config || !config->model_dir || !*config->model_dir)
    {
        write_err(err_buf, err_buf_size, "model_dir is required");
        return nullptr;
    }

    auto engine = std::make_unique<qi_engine>();
    acquire_gpu_instance();
    engine->model_dir_utf8 = config->model_dir;
    engine->model_dir = utf8_to_path(config->model_dir);
    engine->low_vram = config->low_vram;
    engine->num_threads = config->num_threads;
    engine->keep_resident = config->keep_resident != 0;

    if (engine->model_dir.find(PATHSTR("z-image-turbo")) != path_t::npos)
    {
        engine->is_turbo = true;
        engine->default_guidance_scale = 0.f;
        engine->scheduler_shift = 3.f;
        engine->default_steps = 9;
    }
    else
    {
        engine->is_turbo = false;
        engine->default_guidance_scale = 1.f;
        engine->scheduler_shift = 6.f;
        engine->default_steps = 28;
    }

    // Fail fast if essential model files are missing
    {
        namespace fs = std::filesystem;
        const fs::path base(engine->model_dir);
        const fs::path vocab_path = base / "vocab.txt";
        const fs::path unified_bin = base / (engine->is_turbo
            ? "z_image_turbo_transformer_unified.ncnn.bin"
            : "z_image_transformer_unified.ncnn.bin");
        if (!fs::exists(vocab_path) || !fs::exists(unified_bin))
        {
            write_err(err_buf, err_buf_size, "missing required Z-Image model files in model_dir");
            release_gpu_instance();
            return nullptr;
        }
    }

    int gpuid = config->gpu_id;
    if (gpuid == 233)
        gpuid = ncnn::get_default_gpu_index();
    engine->gpuid = gpuid;

    engine->opt = ncnn::Option();
    engine->opt.vulkan_device_index = gpuid;
    engine->opt.use_vulkan_compute = gpuid >= 0;
    engine->opt.use_fp16_packed = false;
    engine->opt.use_fp16_storage = false;
    engine->opt.use_fp16_arithmetic = false;
    engine->opt.use_bf16_packed = true;
    engine->opt.use_bf16_storage = true;
    // Keep stock ncnn Gemm off coopmat (avoids bf16-cm driver bug); QuantGemm runs its own coopmat shader.
    engine->opt.use_cooperative_matrix = false;
    engine->opt.use_winograd_convolution = false;
    if (config->num_threads > 0)
        engine->opt.num_threads = config->num_threads;

    if (gpuid >= 0)
    {
        ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(gpuid);
        if (vkdev)
            engine->heap_budget_mb = vkdev->get_heap_budget();
    }

    emit_log(QI_LOG_INFO, "zimage", "Created Z-Image engine (turbo=%d, gpu=%d, vram_budget=%u MiB, keep_resident=%d)",
             engine->is_turbo ? 1 : 0, gpuid, engine->heap_budget_mb, engine->keep_resident ? 1 : 0);

    return engine.release();
}

QI_API void qi_engine_destroy(qi_engine_t* engine)
{
    if (!engine)
        return;
    engine->unload_all();
    delete engine;
    release_gpu_instance();
}

QI_API void qi_engine_unload(qi_engine_t* engine)
{
    if (!engine)
        return;
    engine->unload_all();
}

QI_API int32_t qi_engine_is_loaded(qi_engine_t* engine)
{
    return (engine && engine->models_loaded) ? 1 : 0;
}

QI_API void qi_engine_cancel(qi_engine_t* engine)
{
    if (engine)
        engine->cancel_requested.store(true, std::memory_order_relaxed);
}

QI_API int32_t qi_engine_generate(
    qi_engine_t* engine,
    const qi_generate_request_t* request,
    qi_progress_cb progress_cb,
    void* user_data,
    qi_generate_result_t* out_result)
{
    if (!out_result)
        return -1;
    std::memset(out_result, 0, sizeof(*out_result));

    if (!engine || !request || !request->prompt)
    {
        out_result->status_code = -1;
        out_result->error_message = dup_cstr("invalid engine or request");
        return -1;
    }

    engine->cancel_requested.store(false, std::memory_order_relaxed);
    const auto t_total = std::chrono::steady_clock::now();

    const int raw_w = request->width > 0 ? request->width : 1024;
    const int raw_h = request->height > 0 ? request->height : 1024;
    const int width = std::clamp(((raw_w + 15) / 16) * 16, 64, 4096);
    const int height = std::clamp(((raw_h + 15) / 16) * 16, 64, 4096);
    const int steps = std::clamp(request->steps > 0 ? request->steps : engine->default_steps, 1, 100);
    const int batch = std::clamp(request->batch > 0 ? request->batch : 1, 1, 8);
    const uint64_t base_seed = request->seed != 0
        ? request->seed
        : static_cast<uint64_t>(std::random_device{}());

    const std::string fmt = (request->output_format && *request->output_format)
        ? std::string(request->output_format)
        : std::string("png");

    // Turbo defaults to CFG=0 (no negative prompt pass); Base or explicit negative prompt + scale>1 uses CFG.
    const bool has_neg = request->negative_prompt && *request->negative_prompt;
    const float guidance_scale = engine->is_turbo
        ? 0.f
        : (request->guidance_scale > 0.f ? request->guidance_scale : engine->default_guidance_scale);
    const bool apply_cfg = (!engine->is_turbo) && (guidance_scale > 0.f);

    int vae_tile_width = width;
    int vae_tile_height = height;
    if (engine->heap_budget_mb > 0)
    {
        int max_tile_area = (int)((float)engine->heap_budget_mb / 6000.f * 1024.f * 1024.f);
        ZImage::get_optimal_tile_size(width, height, max_tile_area, &vae_tile_width, &vae_tile_height);
    }
    const bool use_vae_tiled = (vae_tile_width < width || vae_tile_height < height);

    engine->ensure_loaded(width, height, use_vae_tiled);

    // 1. Tokenize + Text Encoder
    const auto t_te = std::chrono::steady_clock::now();
    std::vector<int> input_ids;
    std::vector<int> neg_input_ids;
    engine->tokenizer->encode(utf8_to_path(request->prompt), input_ids);
    if (apply_cfg)
    {
        engine->tokenizer->encode(has_neg ? utf8_to_path(request->negative_prompt) : path_t(), neg_input_ids);
    }

    ncnn::Mat cap;
    ncnn::Mat neg_cap;
    if (engine->te_resident && engine->text_encoder)
    {
        engine->text_encoder->process(input_ids, cap);
        if (apply_cfg)
            engine->text_encoder->process(neg_input_ids, neg_cap);
    }
    else
    {
        ZImage::TextEncoder tmp_te;
        tmp_te.load(engine->model_dir, engine->effective_opt);
        tmp_te.process(input_ids, cap);
        if (apply_cfg)
            tmp_te.process(neg_input_ids, neg_cap);
    }

    ncnn::Mat cap_embed;
    ncnn::Mat neg_cap_embed;
    engine->cap_embedder->process(cap, cap_embed);
    if (apply_cfg)
        engine->cap_embedder->process(neg_cap, neg_cap_embed);

    std::vector<ncnn::Mat> latents(batch);
    for (int b = 0; b < batch; b++)
    {
        ZImage::generate_latent(width, height, static_cast<int>(base_seed + b), latents[b]);
    }
    const int num_patches_w = latents[0].w / 2;
    const int num_patches_h = latents[0].h / 2;

    ncnn::Mat x_cos, x_sin, cap_cos, cap_sin, unified_cos, unified_sin;
    ZImage::generate_x_freqs(num_patches_w, num_patches_h, cap.h, x_cos, x_sin);
    ZImage::generate_cap_freqs(cap.h, cap_cos, cap_sin);
    ZImage::concat_along_h(x_cos, cap_cos, unified_cos);
    ZImage::concat_along_h(x_sin, cap_sin, unified_sin);

    ncnn::Mat neg_x_cos, neg_x_sin, neg_cap_cos, neg_cap_sin, neg_unified_cos, neg_unified_sin;
    if (apply_cfg)
    {
        ZImage::generate_x_freqs(num_patches_w, num_patches_h, neg_cap.h, neg_x_cos, neg_x_sin);
        ZImage::generate_cap_freqs(neg_cap.h, neg_cap_cos, neg_cap_sin);
        ZImage::concat_along_h(neg_x_cos, neg_cap_cos, neg_unified_cos);
        ZImage::concat_along_h(neg_x_sin, neg_cap_sin, neg_unified_sin);
    }

    ncnn::Mat cap_refine;
    ncnn::Mat neg_cap_refine;
    engine->context_refiner->process(cap_embed, cap_cos, cap_sin, cap_refine);
    if (apply_cfg)
        engine->context_refiner->process(neg_cap_embed, neg_cap_cos, neg_cap_sin, neg_cap_refine);

    out_result->timings.text_encoder_ms = elapsed_ms(t_te);

    // 2. DiT Denoising Loop
    const auto t_dit = std::chrono::steady_clock::now();
    std::vector<float> sigmas;
    std::vector<float> timesteps;
    ZImage::prepare_timestamps(steps, engine->scheduler_shift, sigmas, timesteps);

    ncnn::Mat t_embeds;
    engine->t_embedder->process(timesteps, t_embeds);

    for (int b = 0; b < batch; b++)
    {
        ncnn::Mat x;
        ZImage::patchify(latents[b], x);

        for (int z = 0; z < steps; z++)
        {
            if (engine->cancel_requested.load(std::memory_order_relaxed))
            {
                out_result->status_code = -2;
                out_result->error_message = dup_cstr("generation cancelled");
                return -2;
            }

            ncnn::Mat t_embed = t_embeds.row_range(z, 1).clone();

            ncnn::Mat x_embed;
            engine->all_x_embedder->process(x, x_embed);

            ncnn::Mat x_embed_refine;
            engine->noise_refiner->process(x_embed, x_cos, x_sin, t_embed, x_embed_refine);

            ncnn::Mat unified_embed;
            ZImage::concat_along_h(x_embed_refine, cap_refine, unified_embed);

            ncnn::Mat unified;
            engine->unified_refiner->process(unified_embed, unified_cos, unified_sin, t_embed, unified);

            ncnn::Mat unified_final;
            engine->all_final_layer->process(unified, t_embed, unified_final);

            if (apply_cfg)
            {
                ncnn::Mat neg_unified_embed;
                ZImage::concat_along_h(x_embed_refine, neg_cap_refine, neg_unified_embed);

                ncnn::Mat neg_unified;
                engine->unified_refiner->process(neg_unified_embed, neg_unified_cos, neg_unified_sin, t_embed, neg_unified);

                ncnn::Mat neg_unified_final;
                engine->all_final_layer->process(neg_unified, t_embed, neg_unified_final);

                const size_t total = x.total();
                for (size_t i = 0; i < total; i++)
                {
                    float pos = unified_final[i];
                    float neg = neg_unified_final[i];
                    unified_final[i] = pos + guidance_scale * (pos - neg);
                }
            }

            const float dt = sigmas[z + 1] - sigmas[z];
            const size_t total = x.total();
            for (size_t i = 0; i < total; i++)
            {
                x[i] = x[i] - dt * unified_final[i];
            }

            if (progress_cb)
                progress_cb(z + 1, steps, user_data);
        }

        ZImage::unpatchify(x, latents[b]);
    }
    out_result->timings.transformer_ms = elapsed_ms(t_dit);

    // 3. VAE Decode + In-Memory Encode
    const auto t_vae = std::chrono::steady_clock::now();
    auto* items = static_cast<qi_image_item_t*>(std::calloc(batch, sizeof(qi_image_item_t)));
    if (!items)
    {
        out_result->status_code = -1;
        out_result->error_message = dup_cstr("out of memory allocating image items");
        return -1;
    }

    for (int b = 0; b < batch; b++)
    {
        const float vae_scaling_factor = 0.3611f;
        const float vae_shift_factor = 0.1159f;
        for (size_t i = 0; i < latents[b].total(); i++)
        {
            latents[b][i] = latents[b][i] / vae_scaling_factor + vae_shift_factor;
        }

        ncnn::Mat outimage;
        if (use_vae_tiled)
            engine->vae_decoder->process_tiled(latents[b], vae_tile_width, vae_tile_height, outimage);
        else
            engine->vae_decoder->process(latents[b], outimage);

        std::vector<uint8_t> encoded;
        bool ok = false;
        if (fmt == "jpeg" || fmt == "jpg")
            ok = encode_jpeg_mem(outimage, encoded);
        else if (fmt == "webp")
            ok = encode_webp_mem(outimage, encoded);
        else
            ok = encode_png_mem(outimage, encoded);

        if (!ok || encoded.empty())
        {
            out_result->images = items;
            out_result->image_count = b;
            qi_result_free(out_result);
            out_result->status_code = -1;
            out_result->error_message = dup_cstr("failed to encode output image");
            return -1;
        }

        uint8_t* buf = static_cast<uint8_t*>(std::malloc(encoded.size()));
        if (!buf)
        {
            out_result->images = items;
            out_result->image_count = b;
            qi_result_free(out_result);
            out_result->status_code = -1;
            out_result->error_message = dup_cstr("out of memory allocating encoded buffer");
            return -1;
        }
        std::memcpy(buf, encoded.data(), encoded.size());
        items[b].data = buf;
        items[b].size = encoded.size();
        items[b].width = outimage.w;
        items[b].height = outimage.h;
        items[b].seed = base_seed + b;
    }
    out_result->timings.vae_decoder_ms = elapsed_ms(t_vae);
    out_result->timings.total_ms = elapsed_ms(t_total);
    out_result->images = items;
    out_result->image_count = batch;
    out_result->status_code = 0;

    if (!engine->keep_resident)
        engine->unload_all();

    emit_log(QI_LOG_INFO, "zimage", "Generated %dx%d (%d steps): te=%.0fms dit=%.0fms vae=%.0fms total=%.0fms",
             width, height, steps,
             out_result->timings.text_encoder_ms,
             out_result->timings.transformer_ms,
             out_result->timings.vae_decoder_ms,
             out_result->timings.total_ms);

    return 0;
}

QI_API void qi_result_free(qi_generate_result_t* result)
{
    if (!result)
        return;
    if (result->error_message)
    {
        std::free(result->error_message);
        result->error_message = nullptr;
    }
    if (result->images)
    {
        for (int i = 0; i < result->image_count; i++)
        {
            if (result->images[i].data)
                std::free(result->images[i].data);
        }
        std::free(result->images);
        result->images = nullptr;
    }
    result->image_count = 0;
}

} // extern "C"
