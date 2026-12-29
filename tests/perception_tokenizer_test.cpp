#include "perception/bpe_engine.h"
#include "perception/dynamic_regex.h"
#include "perception/prompt_template.h"
#include "perception/tokenizer_config.h"
#include "responder/detokenizer.h"
#include "server/think_parser.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace opengp::perception;
using namespace opengp::responder;
using namespace opengp::server;

#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "FAILED at line " << __LINE__ << ": " #condition "\n"; std::abort(); \
} } while (false)

static std::string join_chunks(const std::vector<std::string> & chunks) {
    std::string out;
    for (const auto & c : chunks) out += c;
    return out;
}

static void test_dynamic_regex_qwen_issue4() {
    DynamicRegex dr;
    dr.configure_from_pre("qwen2");

    const std::string passage =
        "Paragraphs are the building blocks of papers. Many students define paragraphs in terms of length: "
        "a paragraph is a group of at least five sentences, a paragraph is half a page long, etc. "
        "In reality, though, the unity and coherence of ideas among sentences is what constitutes a paragraph. "
        "A paragraph is defined as \xE2\x80\x9C" "a group of sentences or a single sentence that forms a unit\xE2\x80\x9D (Lunsford and Connors 116). "
        "Length and appearance do not determine whether a section in a paper is a paragraph.";

    const auto chunks = dr.split(passage);
    CHECK(join_chunks(chunks) == passage);

    // Every word previously corrupted by broken \p{L}/\p{N} must remain intact
    auto has_chunk = [&](const std::string & target) {
        for (const auto & c : chunks) {
            if (c == target) return true;
        }
        return false;
    };

    CHECK(chunks[0] == "Paragraphs");
    CHECK(has_chunk(" papers"));
    CHECK(has_chunk("."));
    CHECK(has_chunk(" paragraphs"));
    CHECK(has_chunk(" length"));
    CHECK(has_chunk(":"));
    CHECK(has_chunk(" group"));
    CHECK(has_chunk(" sentences"));
    CHECK(has_chunk(","));
    CHECK(has_chunk(" Length"));
    CHECK(has_chunk(" appearance"));
    CHECK(has_chunk(" paper"));
    CHECK(has_chunk(" ("));
    CHECK(has_chunk("Lunsford"));
    CHECK(has_chunk("1"));
    CHECK(has_chunk("6"));
    CHECK(has_chunk(")."));

    // Verify qwen35 uses identical single-digit rules
    DynamicRegex dr35;
    dr35.configure_from_pre("qwen35");
    CHECK(dr35.split(passage) == chunks);

    // Verify role headers do not fuse trailing newlines
    const auto role_chunks = dr.split("user\nassistant\n");
    CHECK(role_chunks.size() == 4);
    CHECK(role_chunks[0] == "user");
    CHECK(role_chunks[1] == "\n");
    CHECK(role_chunks[2] == "assistant");
    CHECK(role_chunks[3] == "\n");
}

static void test_dynamic_regex_unicode_and_llama3() {
    DynamicRegex qwen;
    qwen.configure_from_pre("qwen2");

    // Case-insensitive contractions, multi-space indentation, CJK, accented Latin, Cyrillic, emojis
    {
        const std::string s = "DON'T I'VE We'LL    foo\n\n\xE4\xBD\xA0\xE5\xA5\xBD" "123 caf\xC3\xA9";
        const auto c = qwen.split(s);
        CHECK(join_chunks(c) == s);
        CHECK(c[0] == "DON");
        CHECK(c[1] == "'T");
        CHECK(c[2] == " I");
        CHECK(c[3] == "'VE");
        CHECK(c[4] == " We");
        CHECK(c[5] == "'LL");
        CHECK(c[6] == "   ");
        CHECK(c[7] == " foo");
        CHECK(c[8] == "\n\n");
        CHECK(c[9] == "\xE4\xBD\xA0\xE5\xA5\xBD");
        CHECK(c[10] == "1");
        CHECK(c[11] == "2");
        CHECK(c[12] == "3");
        CHECK(c[13] == " caf\xC3\xA9");
    }

    // Invalid UTF-8 bytes must never be dropped or cause out-of-bounds reads
    {
        const std::string raw = std::string("hi ") + "\xFF\xFE\x80" + " ok";
        const auto c = qwen.split(raw);
        CHECK(join_chunks(c) == raw);
    }
}

static void test_dynamic_regex_llama3_digits() {
    for (const char * pre : { "llama3", "llama-bpe" }) {
        DynamicRegex llama;
        llama.configure_from_pre(pre);
        const auto c = llama.split("2026 12345");
        CHECK(c.size() == 5);
        CHECK(c[0] == "202");
        CHECK(c[1] == "6");
        CHECK(c[2] == " ");
        CHECK(c[3] == "123");
        CHECK(c[4] == "45");
    }
}

static std::string gpt2_encode_bytes(const BpeEngine & bpe, const std::string & raw) {
    std::string out;
    const auto & b2u = bpe.byte_to_unicode();
    for (unsigned char c : raw) {
        out += b2u.at(c);
    }
    return out;
}

static void test_bpe_special_tokens_and_roundtrip() {
    // Build a synthetic Qwen3-like GGUF vocabulary with all 256 byte tokens, merges,
    // CONTROL (<|im_start|>, <|im_end|>) and USER_DEFINED (<think>, </think>, <tool_call>) tokens.
    BpeEngine helper;
    std::vector<std::string> tokens;
    std::vector<int32_t>     token_types;
    std::vector<std::string> merges;

    // 0..255: all 256 GPT-2 byte-level base tokens (type 1 = NORMAL)
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(helper.byte_to_unicode().at(static_cast<uint8_t>(b)));
        token_types.push_back(1);
    }

    auto add_merged_word = [&](const std::string & raw) {
        std::string cur = gpt2_encode_bytes(helper, raw.substr(0, 1));
        for (size_t i = 1; i < raw.size(); ++i) {
            std::string next = gpt2_encode_bytes(helper, raw.substr(i, 1));
            std::string comb = cur + next;
            bool exists = false;
            for (const auto & t : tokens) {
                if (t == comb) { exists = true; break; }
            }
            if (!exists) {
                tokens.push_back(comb);
                token_types.push_back(1);
                merges.push_back(cur + " " + next);
            }
            cur = comb;
        }
    };

    add_merged_word("Paragraphs");
    add_merged_word(" papers");
    add_merged_word(" paragraphs");
    add_merged_word(" group");
    add_merged_word(" Length");
    add_merged_word(" appearance");
    add_merged_word(" user");
    add_merged_word("user");
    add_merged_word("assistant");
    add_merged_word("\n\n");

    const int32_t id_im_start  = static_cast<int32_t>(tokens.size());
    tokens.push_back("<|im_start|>");  token_types.push_back(3); // CONTROL
    const int32_t id_im_end    = static_cast<int32_t>(tokens.size());
    tokens.push_back("<|im_end|>");    token_types.push_back(3); // CONTROL
    const int32_t id_think     = static_cast<int32_t>(tokens.size());
    tokens.push_back("<think>");       token_types.push_back(4); // USER_DEFINED
    const int32_t id_end_think = static_cast<int32_t>(tokens.size());
    tokens.push_back("</think>");      token_types.push_back(4); // USER_DEFINED
    const int32_t id_tool      = static_cast<int32_t>(tokens.size());
    tokens.push_back("<tool_call>");   token_types.push_back(4); // USER_DEFINED

    const char * tmp_path = "/tmp/opengp_perception_tokenizer_test.gguf";
    {
        struct gguf_context * wctx = gguf_init_empty();
        CHECK(wctx != nullptr);
        gguf_set_val_str(wctx, "general.architecture", "qwen3");
        gguf_set_val_str(wctx, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(wctx, "tokenizer.ggml.pre", "qwen2");
        gguf_set_val_u32(wctx, "tokenizer.ggml.eos_token_id", static_cast<uint32_t>(id_im_end));

        std::vector<const char *> tok_ptrs;
        tok_ptrs.reserve(tokens.size());
        for (const auto & t : tokens) tok_ptrs.push_back(t.c_str());
        gguf_set_arr_str(wctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
        gguf_set_arr_data(wctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());

        std::vector<const char *> merge_ptrs;
        merge_ptrs.reserve(merges.size());
        for (const auto & m : merges) merge_ptrs.push_back(m.c_str());
        gguf_set_arr_str(wctx, "tokenizer.ggml.merges", merge_ptrs.data(), merge_ptrs.size());

        CHECK(gguf_write_to_file(wctx, tmp_path, /*only_meta=*/true));
        gguf_free(wctx);
    }

    struct gguf_init_params params = { true, nullptr };
    struct gguf_context * rctx = gguf_init_from_file(tmp_path, params);
    CHECK(rctx != nullptr);

    TokenizerConfig cfg;
    CHECK(cfg.parse_from_gguf(rctx));
    CHECK(cfg.tokenizer_type == TokenizerType::BPE);

    BpeEngine bpe;
    CHECK(bpe.load_from_gguf(rctx, cfg));
    gguf_free(rctx);
    std::remove(tmp_path);

    DynamicRegex chunker;
    chunker.configure_from_pre(cfg.pre_tokenizer);

    // 1. Verify <think>, </think>, <|im_start|>, <|im_end|>, <tool_call> emit exact special token IDs
    const std::string prompt =
        "<|im_start|>user\nParagraphs papers<tool_call><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    std::vector<std::string> chunks;
    const auto ids = bpe.tokenize_bpe(prompt, chunker, &chunks);

    const int32_t id_user       = bpe.token_to_id("user");
    const int32_t id_assistant  = bpe.token_to_id("assistant");
    const int32_t id_nl         = bpe.token_to_id(gpt2_encode_bytes(bpe, "\n"));
    const int32_t id_nl2        = bpe.token_to_id(gpt2_encode_bytes(bpe, "\n\n"));
    const int32_t id_paragraphs = bpe.token_to_id("Paragraphs");
    const int32_t id_sp_papers  = bpe.token_to_id(gpt2_encode_bytes(bpe, " papers"));

    const std::vector<int32_t> expected = {
        id_im_start, id_user, id_nl, id_paragraphs, id_sp_papers, id_tool, id_im_end, id_nl,
        id_im_start, id_assistant, id_nl, id_think, id_nl2, id_end_think, id_nl2
    };
    CHECK(ids == expected);

    // 2. Verify round-trip through Detokenizer
    Detokenizer detok;
    detok.init(cfg, bpe);
    std::string decoded;
    for (int32_t id : ids) decoded += detok.push_token(id);
    decoded += detok.flush();
    CHECK(decoded == prompt);

    // 3. Verify literal GPT-2 sentinel character 'Ġ' ("\xC4\xA0") in user text does NOT collide with " papers"
    const std::string literal_g = "\xC4\xA0" "papers";
    const auto lit_ids = bpe.tokenize_bpe(literal_g, chunker);
    for (int32_t id : lit_ids) {
        CHECK(id != id_sp_papers);
    }
    detok.reset();
    std::string decoded_g;
    for (int32_t id : lit_ids) decoded_g += detok.push_token(id);
    decoded_g += detok.flush();
    CHECK(decoded_g == literal_g);
}

static void test_prompt_template_thinking_variants() {
    // 1. Qwen2.5 (no <think> in template) — --no-think must NOT inject <think> tags
    {
        TokenizerConfig cfg;
        cfg.pre_tokenizer = "qwen2";
        cfg.chat_template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        CHECK(!PromptTemplate::supports_thinking(cfg));
        CHECK(!PromptTemplate::prefills_think_tag(cfg, true));
        CHECK(!PromptTemplate::prefills_think_tag(cfg, false));

        const std::string t_on  = PromptTemplate::format(cfg, "Hi", "", true);
        const std::string t_off = PromptTemplate::format(cfg, "Hi", "", false);
        CHECK(t_on  == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
        CHECK(t_off == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }

    // 2. Qwen3 (hybrid thinking: <think>\n in message loop, ONLY <think>\n\n</think>\n\n in add_generation_prompt)
    {
        TokenizerConfig cfg;
        cfg.pre_tokenizer = "qwen2";
        cfg.chat_template =
            "{%- for message in messages %}"
            "{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning + '\\n</think>\\n\\n' + content }}"
            "{%- endfor %}"
            "{%- if add_generation_prompt %}"
            "{{- '<|im_start|>assistant\\n' }}"
            "{%- if enable_thinking is defined and enable_thinking is false %}"
            "{{- '<think>\\n\\n</think>\\n\\n' }}"
            "{%- endif %}{%- endif %}";
        CHECK(PromptTemplate::supports_thinking(cfg));
        CHECK(!PromptTemplate::prefills_think_tag(cfg, true));
        CHECK(!PromptTemplate::prefills_think_tag(cfg, false));

        CHECK(PromptTemplate::format(cfg, "Hi", "", true) ==
              "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
        CHECK(PromptTemplate::format(cfg, "Hi", "", false) ==
              "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }

    // 3. Qwen3.5 (prefills <think>\n in add_generation_prompt when enable_thinking == true)
    {
        TokenizerConfig cfg;
        cfg.pre_tokenizer = "qwen35";
        cfg.chat_template =
            "{%- if add_generation_prompt %}"
            "{{- '<|im_start|>assistant\\n' }}"
            "{%- if enable_thinking is defined and enable_thinking is false %}"
            "{{- '<think>\\n\\n</think>\\n\\n' }}"
            "{%- else %}"
            "{{- '<think>\\n' }}"
            "{%- endif %}{%- endif %}";
        CHECK(PromptTemplate::supports_thinking(cfg));
        CHECK(PromptTemplate::prefills_think_tag(cfg, true));
        CHECK(!PromptTemplate::prefills_think_tag(cfg, false));

        CHECK(PromptTemplate::format(cfg, "Hi", "", true) ==
              "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
        CHECK(PromptTemplate::format(cfg, "Hi", "", false) ==
              "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }

    // 4. QwQ / Qwen3-Thinking (unconditional <think>\n prefill)
    {
        TokenizerConfig cfg;
        cfg.pre_tokenizer = "qwen2";
        cfg.chat_template = "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";
        CHECK(PromptTemplate::supports_thinking(cfg));
        CHECK(PromptTemplate::prefills_think_tag(cfg, true));
        CHECK(PromptTemplate::format(cfg, "Hi", "", true) ==
              "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    }

    // 5. Multi-turn history strips <think>...</think> from prior assistant turns
    {
        TokenizerConfig cfg;
        cfg.pre_tokenizer = "qwen2";
        cfg.chat_template = "<|im_start|>{% if add_generation_prompt %}<think>\n\n</think>\n\n{% endif %}";
        const std::vector<ChatMessage> msgs = {
            { "user",      "First Q" },
            { "assistant", "<think>\nsecret reasoning\n</think>\n\nFirst A" },
            { "user",      "Second Q" },
        };
        const std::string formatted = PromptTemplate::format_messages(cfg, msgs, true);
        CHECK(formatted ==
              "<|im_start|>user\nFirst Q<|im_end|>\n"
              "<|im_start|>assistant\nFirst A<|im_end|>\n"
              "<|im_start|>user\nSecond Q<|im_end|>\n"
              "<|im_start|>assistant\n");
    }

    // 6. llama-bpe uses LLaMA-3 headers
    {
        TokenizerConfig cfg;
        cfg.pre_tokenizer = "llama-bpe";
        const std::string formatted = PromptTemplate::format(cfg, "Hello");
        CHECK(formatted.find("<|begin_of_text|><|start_header_id|>user<|end_header_id|>") == 0);
    }
}

static void run_think_parser_char_by_char(bool enabled, bool starts_in_think,
                                          const std::string & input,
                                          const std::string & exp_reasoning,
                                          const std::string & exp_content) {
    // Whole-string feed
    {
        ThinkParser p(enabled, starts_in_think);
        std::string r, c;
        p.feed(input, r, c);
        p.flush(r, c);
        CHECK(r == exp_reasoning);
        CHECK(c == exp_content);
    }
    // 1-byte-at-a-time streaming feed
    {
        ThinkParser p(enabled, starts_in_think);
        std::string r, c;
        for (size_t i = 0; i < input.size(); ++i) {
            p.feed(input.substr(i, 1), r, c);
        }
        p.flush(r, c);
        CHECK(r == exp_reasoning);
        CHECK(c == exp_content);
    }
}

static void test_think_parser() {
    // Qwen3: emits <think>...</think>\n\nAnswer
    run_think_parser_char_by_char(true, false,
                                  "<think>\nLet me check.\n</think>\n\nNo mistakes.",
                                  "\nLet me check.\n", "No mistakes.");

    // Qwen3.5 / QwQ: prompt prefilled <think>\n, output starts in thinking
    run_think_parser_char_by_char(true, true,
                                  "Step 1\n</think>\n\nFinal answer.",
                                  "Step 1\n", "Final answer.");

    // Non-thinking output starting with '<' (e.g. HTML) must not be swallowed
    run_think_parser_char_by_char(true, false,
                                  "<div>hello</div>",
                                  "", "<div>hello</div>");

    // Partial </think false alarm inside thinking
    run_think_parser_char_by_char(true, true,
                                  "a < b and </t not close</think>\n\nDone",
                                  "a < b and </t not close", "Done");

    // Unclosed thinking flushed cleanly to reasoning_content
    run_think_parser_char_by_char(true, false,
                                  "<think>still thinking...",
                                  "still thinking...", "");

    // Disabled parser passes <think> straight through as content
    run_think_parser_char_by_char(false, false,
                                  "<think>raw</think>ok",
                                  "", "<think>raw</think>ok");
}

static void test_cli_think_renderer() {
    // 1. Qwen3.5 prefilled <think>\n: streams [Start thinking] ... [End thinking] + answer (no raw </think>)
    {
        std::ostringstream oss;
        CliThinkRenderer r(oss, /*enabled=*/true, /*starts_in_think=*/true, /*use_ansi=*/false);
        const std::string out = "Checking spelling.\n</think>\n\nNo mistakes.";
        for (size_t i = 0; i < out.size(); ++i) r.push(out.substr(i, 1));
        r.finish();
        CHECK(oss.str() == "[Start thinking]\n\nChecking spelling.\n[End thinking]\n\nNo mistakes.");
    }

    // 2. Qwen3 explicit <think>\n...\n</think>\n\nAnswer
    {
        std::ostringstream oss;
        CliThinkRenderer r(oss, /*enabled=*/true, /*starts_in_think=*/false, /*use_ansi=*/false);
        r.push("<think>\n");
        r.push("Step 1");
        r.push("</think>\n\nFinal.");
        r.finish();
        CHECK(oss.str() == "[Start thinking]\n\nStep 1\n[End thinking]\n\nFinal.");
    }

    // 3. Unclosed reasoning (e.g. max_tokens reached during thinking) closes cleanly
    {
        std::ostringstream oss;
        CliThinkRenderer r(oss, /*enabled=*/true, /*starts_in_think=*/true, /*use_ansi=*/false);
        r.push("Still thinking");
        r.finish();
        CHECK(oss.str() == "[Start thinking]\n\nStill thinking\n[End thinking]");
    }

    // 4. Disabled (--no-think / non-thinking model) prints raw text untouched
    {
        std::ostringstream oss;
        CliThinkRenderer r(oss, /*enabled=*/false, /*starts_in_think=*/false, /*use_ansi=*/false);
        r.push("Plain answer.");
        r.finish();
        CHECK(oss.str() == "Plain answer.");
    }
}

int main() {
    test_dynamic_regex_qwen_issue4();
    test_dynamic_regex_unicode_and_llama3();
    test_dynamic_regex_llama3_digits();
    test_bpe_special_tokens_and_roundtrip();
    test_prompt_template_thinking_variants();
    test_think_parser();
    test_cli_think_renderer();
    std::cout << "All perception tokenizer, template, and ThinkParser tests passed!\n";
    return 0;
}
