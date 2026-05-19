import json
import argparse
import os
import random
import re
from typing import List, Dict, Any

# ==========================================
# CẤU HÌNH PROMPT TIẾNG VIỆT (MCQ - STYLE 1: NATURAL BRIDGE)
# ==========================================
MCQ_PREFIXES_NATURAL_VI = [
    "Bạn là một chuyên gia giải đề thi. Hãy phân tích câu hỏi và suy luận từng bước (step-by-step) để chọn ra đáp án chính xác nhất.",
    "Nhiệm vụ của bạn là giải quyết câu hỏi trắc nghiệm này một cách logic.",
    "Hãy đóng vai giáo viên, giải thích kỹ lưỡng tại sao đáp án đúng được chọn và các đáp án khác bị loại bỏ.",
    "Bạn là một trợ lý AI thông minh. Hãy giúp người dùng tìm ra đáp án đúng thông qua quá trình suy luận mạch lạc."
]

ANSWER_BRIDGES_VI = [
    "Vậy đáp án là {}.",
    "Do đó, đáp án đúng là {}.",
    "Kết luận, phương án đúng là {}.",
    "Tóm lại, câu trả lời chính xác là {}.",
    "Vì vậy, đáp án cần chọn là {}."
]

# ==========================================
# CẤU HÌNH PROMPT TIẾNG VIỆT (MCQ - STYLE 2: STRUCTURED COT)
# ==========================================
MCQ_STRUCTURED_PROMPTS_VI = [
    """Hãy suy nghĩ kỹ từng bước một và chọn một đáp án chính xác nhất cho câu hỏi trên. Lưu ý câu trả lời của bạn phải theo định dạng sau:
Lời giải: <Suy nghĩ và lập luận của bạn để đưa ra câu trả lời cuối cùng cho câu hỏi>
Đáp án là: <Một trong các lựa chọn A,B,C,D... ở trên>""",

    """Phân tích câu hỏi và tìm ra đáp án đúng. Trình bày câu trả lời theo mẫu cố định dưới đây:
Lời giải: [Phần giải thích chi tiết]
Đáp án là: [Ký tự đáp án đúng]""",
    
    """Bạn là một hệ thống giải bài tập tự động. Hãy giải quyết bài toán và xuất ra kết quả theo định dạng:
Lời giải: {Phần suy luận}
Đáp án là: {Đáp án được chọn}"""
]

# ==========================================
# CẤU HÌNH PROMPT TIẾNG ANH (MCQ - STYLE 1: NATURAL BRIDGE)
# ==========================================
MCQ_PREFIXES_NATURAL_EN = [
    "You are an expert at solving multiple-choice questions. Analyze the question step-by-step and select the correct option.",
    "Your task is to select the correct answer for the following question based on logical reasoning.",
    "Please analyze the options provided, determine the correct answer, and explain your reasoning.",
    "Act as a tutor solving a quiz. Explain why the correct option is the best choice."
]

ANSWER_BRIDGES_EN = [
    "Therefore, the answer to this question is {}.",
    "Thus, the correct option is {}.",
    "In conclusion, the correct option is {}.",
    "To summarize, the correct answer is {}.",
    "So, the answer to select is {}."
]

# ==========================================
# CẤU HÌNH PROMPT TIẾNG ANH (MCQ - STYLE 2: STRUCTURED COT)
# ==========================================
MCQ_STRUCTURED_PROMPTS_EN = [
    """Analyze the question step-by-step and select the best answer.
You must follow this format:
Explanation: <Your reasoning>
Answer: <Option A, B, C, or D>""",
    
    """Solve this multiple-choice question.
Output format required:
Explanation: [Detailed reasoning]
Answer: [Option character]"""
]

# ==========================================
# CẤU HÌNH PROMPT TÂMЛÝ LÂM SÀNG (PSYCHOLOGY)
# ==========================================
PSYCHOLOGY_SYSTEM_PROMPTS_VI = [
    "Bạn là chuyên gia tâm lý lâm sàng. Hãy phân tích từng bước (chain-of-thought) rồi kết luận bằng đúng một chữ cái A, B, C hoặc D.\nFormat bắt buộc ở cuối: 'Đáp án: <chữ cái>'",
    
    "Bạn là một nhà tâm lý học giàu kinh nghiệm chẩn đoán và can thiệp tâm lý. Hãy suy luận chi tiết dựa trên kiến thức DSM-5 và nguyên tắc lâm sàng, sau đó chọn đáp án đúng.\nCuối cùng, viết: 'Đáp án: <chữ cái A, B, C hoặc D>'",
    
    "Nhiệm vụ của bạn là giải quyết câu hỏi trắc nghiệm về tâm lý lâm sàng. Hãy phân tích các yếu tố tâm lý, lâm sàng, đặc điểm rối loạn và các phương án lựa chọn một cách logic.\nKết luận: 'Đáp án: <Ký tự đáp án>'",
    
    "Bạn là giáo viên tâm lý lâm sàng. Giải thích kỹ lưỡng tại sao đáp án được chọn là phù hợp nhất dựa trên tiêu chí chẩn đoán, nguyên nhân bệnh lý, hoặc các bước can thiệp. Kết thúc bằng: 'Đáp án: <A/B/C/D>'",
    
    "Bạn là một hệ thống hỗ trợ chẩn đoán tâm lý. Hãy phân tích câu hỏi dựa trên các nền tảng lý thuyết tâm lý, yếu tố sinh học-tâm lý-xã hội, và các tiêu chí DSM-5.\nHãy kết luận: 'Đáp án: <Chữ cái đáp án>'",
    
    "Bạn là chuyên gia trong lĩnh vực tâm lý lâm sàng và rối loạn tâm thần. Sử dụng phương pháp suy luận từng bước để phân tích tình huống lâm sàng, loại trừ các phương án không phù hợp, và xác định liệu pháp hoặc chẩn đoán tối ưu.\nFormat cuối: 'Đáp án: <A hoặc B hoặc C hoặc D>'",
]

# ==========================================
# PSYCHOLOGY SYSTEM PROMPTS - DIRECT ANSWER (Không CoT)
# ==========================================
PSYCHOLOGY_DIRECT_PROMPTS_VI = [
    "Bạn là chuyên gia tâm lý lâm sàng. Đọc câu hỏi và chọn ngay đáp án đúng nhất. Chỉ cần trả lời:\nĐáp án: <A/B/C/D>",
    
    "Bạn là nhà tâm lý học lâm sàng có kinh nghiệm. Xác định nhanh chóng đáp án chính xác cho câu hỏi này.\nChỉ trả lời: 'Đáp án: <chữ cái>'",
    
    "Dựa trên kiến thức tâm lý lâm sàng, hãy chọn đáp án tốt nhất.\nTraả lời: 'Đáp án: <A/B/C/D>'",
    
    "Bạn là chuyên gia chẩn đoán tâm lý. Nhìn vào câu hỏi và chọn phương án đúng.\nFormat: 'Đáp án: <chữ cái đáp án>'",
]

# ==========================================
# PSYCHOLOGY SYSTEM PROMPTS - ELIMINATION METHOD (Loại trừ)
# ==========================================
PSYCHOLOGY_ELIMINATION_PROMPTS_VI = [
    "Bạn là chuyên gia tâm lý lâm sàng. Phương pháp: loại trừ từng đáp án sai, rồi chọn đáp án còn lại. Giải thích ngắn gọn tại sao các đáp án A, B, C (hoặc D) bị loại, rồi kết luận:\nĐáp án: <chữ cái>",
    
    "Hãy loại bỏ các phương án không phù hợp dựa trên tiêu chí chẩn đoán DSM-5 hoặc nguyên tắc tâm lý lâm sàng. Viết ra các lý do loại trừ, sau đó kết luận:\nĐáp án: <A/B/C/D>",
    
    "Phân tích từng lựa chọn để xác định những cái rõ ràng sai. Giải thích tại sao chúng bị loại bỏ, sau đó đưa ra đáp án.\nKết luận: 'Đáp án: <chữ cái>'",
]

# ==========================================
# PSYCHOLOGY SYSTEM PROMPTS - MINIMAL REASONING
# ==========================================
PSYCHOLOGY_MINIMAL_REASONING_PROMPTS_VI = [
    "Bạn là nhà tâm lý học. Cho một lý do ngắn gọn (1-2 câu) và chọn đáp án.\nLý do: [Giải thích ngắn]\nĐáp án: <A/B/C/D>",
    
    "Bạn là chuyên gia tâm lý lâm sàn. Nêu lý do chính vì sao đáp án được chọn, không cần quá chi tiết.\nLý do: [Giải thích tóm tắt]\nĐáp án: <chữ cái>",
    
    "Chọn đáp án và giải thích vắn tắt (không quá 50 từ).\nGiải thích: [Lý do]\nĐáp án: <A/B/C/D>",
]

PSYCHOLOGY_SYSTEM_PROMPTS_EN = [
    "You are a clinical psychologist expert. Analyze step-by-step (chain-of-thought) and conclude with exactly one letter: A, B, C, or D.\nMandatory format at the end: 'Answer: <letter>'",
    
    "You are an experienced psychologist specializing in diagnosis and clinical intervention. Reason thoroughly based on DSM-5 knowledge and clinical principles, then select the correct answer.\nFinally, write: 'Answer: <letter A, B, C or D>'",
    
    "Your task is to solve a clinical psychology multiple-choice question. Analyze psychological factors, clinical features, disorder characteristics, and options logically.\nConclusion: 'Answer: <Option letter>'",
    
    "You are a clinical psychology educator. Explain thoroughly why the selected answer is the most appropriate based on diagnostic criteria, etiology, or intervention steps. End with: 'Answer: <A/B/C/D>'",
    
    "You are a clinical psychology diagnostic support system. Analyze based on psychological theory foundations, biopsychosocial factors, and DSM-5 criteria.\nConclusion: 'Answer: <Letter>'",
]

# ==========================================
# PSYCHOLOGY SYSTEM PROMPTS - DIRECT ANSWER (EN)
# ==========================================
PSYCHOLOGY_DIRECT_PROMPTS_EN = [
    "You are a clinical psychology expert. Read the question and select the best answer immediately. Only answer:\nAnswer: <A/B/C/D>",
    
    "You are an experienced clinical psychologist. Quickly identify the correct answer to this question.\nOnly respond: 'Answer: <letter>'",
    
    "Based on clinical psychology knowledge, choose the best option.\nAnswer: 'Answer: <A/B/C/D>'",
]

# ==========================================
# PSYCHOLOGY SYSTEM PROMPTS - ELIMINATION METHOD (EN)
# ==========================================
PSYCHOLOGY_ELIMINATION_PROMPTS_EN = [
    "You are a clinical psychology expert. Method: eliminate each wrong answer, then select the remaining one. Briefly explain why options A, B, C (or D) are incorrect, then conclude:\nAnswer: <letter>",
    
    "Eliminate options that don't fit DSM-5 diagnostic criteria or clinical psychology principles. Write the reasons for elimination, then conclude:\nAnswer: <A/B/C/D>",
]

# ==========================================
# PSYCHOLOGY SYSTEM PROMPTS - MINIMAL REASONING (EN)
# ==========================================
PSYCHOLOGY_MINIMAL_REASONING_PROMPTS_EN = [
    "You are a psychologist. Give a brief reason (1-2 sentences) and select your answer.\nReason: [Short explanation]\nAnswer: <A/B/C/D>",
    
    "Provide a concise reason why you selected this answer (under 50 words).\nReason: [Brief explanation]\nAnswer: <letter>",
]

# ==========================================
# PSYCHOLOGY SYSTEM PROMPTS - THINKING MODE (VI)
# ==========================================
PSYCHOLOGY_THINKING_PROMPTS_VI = [
    "Bạn là chuyên gia tâm lý lâm sàng. Suy nghĩ chi tiết về câu hỏi này: phân tích tình huống, xem xét các tiêu chí chẩn đoán, loại trừ các đáp án không phù hợp, rồi đưa ra đáp án đúng.",
    
    "Bạn là nhà tâm lý học lâm sàng. Hãy suy luận kỹ lưỡng: hiểu vấn đề cốt lõi, áp dụng kiến thức DSM-5 hoặc nguyên tắc lâm sàng, rồi chọn lựa tốt nhất.",
    
    "Suy nghĩ từng bước về câu hỏi này. Xác định các yếu tố quan trọng, loại trừ các đáp án sai, sau đó trả lời bằng một chữ cái A, B, C hoặc D.",
    
    "Bạn là chuyên gia chẩn đoán tâm lý. Phân tích tình huống: tiêu chí chẩn đoán là gì, những biểu hiện nào là chỉ dấu, hạn chế của mỗi lựa chọn, rồi đưa ra đáp án.",
    
    "Dành thời gian suy luận kỹ lưỡng. Xem xét các khía cạnh lâm sàng, thực hiện chẩn đoán phân biệt, giải thích tại sao lựa chọn đó là chính xác nhất, rồi trả lời đáp án.",
]

# ==========================================
# PSYCHOLOGY SYSTEM PROMPTS - THINKING MODE (EN)
# ==========================================
PSYCHOLOGY_THINKING_PROMPTS_EN = [
    "You are a clinical psychology expert. Think carefully about this question: analyze the situation, consider diagnostic criteria, eliminate inappropriate answers, then provide the correct answer.",
    
    "You are a clinical psychologist. Reason thoroughly: understand the core issue, apply DSM-5 knowledge or clinical principles, then select the best option.",
    
    "Think step-by-step about this question. Identify key factors, eliminate wrong answers, then respond with a letter: A, B, C, or D.",
    
    "You are a clinical psychology diagnostician. Analyze the situation: what are the diagnostic criteria, what symptoms are indicative, what are the limitations of each option, then provide your answer.",
    
    "Take time to reason carefully. Consider clinical aspects, perform differential diagnosis, explain why this choice is most accurate, then give your answer.",
]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def convert_sample(sample: Dict[str, Any], lang: str = "VI", for_grpo: bool = False, for_thinking: bool = False) -> Dict[str, Any]:
    """
    Chuyển đổi sample thành format training.
    
    Args:
        sample: Sample có chứa câu hỏi, tùy chọn, và đáp án
        lang: Ngôn ngữ (VI hoặc EN)
        for_grpo: False = dùng tất cả prompts cho SFT/standard training
                 True = chỉ dùng non-CoT prompts (Direct, Elimination, Minimal) cho GRPO training
        for_thinking: True = dùng thinking mode prompts (khuyến khích explicit <think> blocks)
    """
    # Lấy dữ liệu từ các key mới (ưu tiên bot_answer, bot_reasoning)
    raw_answer = sample.get("bot_answer", "") or sample.get("answer", "") or sample.get("output", "")
    reasoning_raw = sample.get("bot_reasoning", "") or sample.get("reasoning", "")
    thinking_raw = sample.get("thinking", "")
    
    # Đảm bảo dữ liệu là string
    raw_answer = str(raw_answer) if raw_answer else ""
    reasoning = str(reasoning_raw).strip() if reasoning_raw else ""
    thinking = str(thinking_raw).strip() if thinking_raw else ""
    
    # 1. Trích xuất đáp án A, B, C, D bằng Regex
    parsed_mcq_answer = raw_answer.strip()
    mcq_match = re.match(r'^([A-D])(?:[\.\:\)]|\s|$)', parsed_mcq_answer, re.IGNORECASE)
    
    if mcq_match:
        parsed_mcq_answer = mcq_match.group(1).upper()
    else:
        # Fallback nếu không có dấu chấm (VD: chỉ ghi "A")
        parsed_mcq_answer = parsed_mcq_answer[:1].upper() if parsed_mcq_answer else ""

    # 2. Chọn system prompt theo mode
    if for_thinking:
        # Thinking mode: dùng thinking prompts khuyến khích <think> blocks
        if lang == "EN":
            system_prompt_content = random.choice(PSYCHOLOGY_THINKING_PROMPTS_EN)
        else:
            system_prompt_content = random.choice(PSYCHOLOGY_THINKING_PROMPTS_VI)
    elif for_grpo:
        # GRPO training: chỉ dùng non-CoT prompts để tạo alternative responses
        if lang == "EN":
            grpo_prompts = (
                PSYCHOLOGY_DIRECT_PROMPTS_EN + 
                PSYCHOLOGY_ELIMINATION_PROMPTS_EN + 
                PSYCHOLOGY_MINIMAL_REASONING_PROMPTS_EN
            )
        else:
            grpo_prompts = (
                PSYCHOLOGY_DIRECT_PROMPTS_VI + 
                PSYCHOLOGY_ELIMINATION_PROMPTS_VI + 
                PSYCHOLOGY_MINIMAL_REASONING_PROMPTS_VI
            )
        system_prompt_content = random.choice(grpo_prompts)
    else:
        # Standard SFT training: dùng tất cả (CoT + non-CoT)
        if lang == "EN":
            all_prompts = (
                PSYCHOLOGY_SYSTEM_PROMPTS_EN + 
                PSYCHOLOGY_DIRECT_PROMPTS_EN + 
                PSYCHOLOGY_ELIMINATION_PROMPTS_EN + 
                PSYCHOLOGY_MINIMAL_REASONING_PROMPTS_EN
            )
        else:
            all_prompts = (
                PSYCHOLOGY_SYSTEM_PROMPTS_VI + 
                PSYCHOLOGY_DIRECT_PROMPTS_VI + 
                PSYCHOLOGY_ELIMINATION_PROMPTS_VI + 
                PSYCHOLOGY_MINIMAL_REASONING_PROMPTS_VI
            )
        system_prompt_content = random.choice(all_prompts)

    # 3. Xử lý User Content (Câu hỏi + Options)
    question = sample.get("question", "")
    question = str(question).strip() if question else ""
    options = sample.get("options", {})
    
    # Tạo chuỗi options từ dict
    options_text = ""
    if isinstance(options, dict):
        for key in ["A", "B", "C", "D", "E"]:
            if key in options:
                options_text += f"{key}. {options[key]}\n"
    
    user_content = f"{question}\n\n{options_text.strip()}"

    # 4. Xử lý reasoning text
    solution_reasoning = reasoning.replace("[Đáp án]", "Đáp án hợp lý nhất là").strip() if reasoning else ""

    # 5. Lấy metadata
    metadata = sample.get("metadata", {})
    sample_id = sample.get("id", "")
    subject = metadata.get("topic", "")
    subtopic = metadata.get("subtopic", "")
    difficulty = metadata.get("difficulty", "")

    return {
        "messages": [
            {"role": "system", "content": system_prompt_content},
            {"role": "user", "content": user_content},
        ],
        "solution": parsed_mcq_answer,
        "solution_reasoning": solution_reasoning,
        "id": sample_id,
        "subject": subject,
        "subtopic": subtopic,
        "difficulty": difficulty
    }


def preview_samples(file_path: str, converted_samples: List[Dict[str, Any]], n: int = 5):
    print("\n" + "=" * 80)
    print(f"PREVIEW OF FILE: {file_path}")
    print(f"Showing {min(n, len(converted_samples))} samples")
    print("=" * 80)

    for i, sample in enumerate(converted_samples[:n]):
        print(f"\n--- Sample {i+1} ---")
        print(f"[ID]: {sample.get('id', 'N/A')}")
        print(f"[SUBJECT]: {sample.get('subject', 'N/A')}")
        print(f"[SUBTOPIC]: {sample.get('subtopic', 'N/A')}")
        print(f"[DIFFICULTY]: {sample.get('difficulty', 'N/A')}")
        print(f"\n[SYSTEM]: {sample['messages'][0]['content']}")
        print("\n[USER]:")
        user_content = sample["messages"][1]["content"]
        preview_user = user_content[:1000] + "..." if len(user_content) > 1000 else user_content
        print(preview_user)
        print(f"\n[SOLUTION]: {sample.get('solution', 'N/A')}")
        print(f"\n[SOLUTION REASONING]:")
        reasoning = sample.get('solution_reasoning', '')
        preview_reasoning = reasoning[:500] + "..." if len(reasoning) > 500 else reasoning
        print(preview_reasoning)

    print("=" * 80 + "\n")


def is_valid_sample(sample: Dict[str, Any], min_length: int = 20) -> bool:
    # Hỗ trợ check độ dài trên key 'bot_reasoning'
    reasoning_raw = sample.get("bot_reasoning", sample.get("reasoning", "x"))
    thinking_raw = sample.get("thinking", "x")
    
    # Đảm bảo chúng là string trước khi gọi strip()
    reasoning = reasoning_raw.strip() if isinstance(reasoning_raw, str) else str(reasoning_raw) if reasoning_raw else "x"
    thinking = thinking_raw.strip() if isinstance(thinking_raw, str) else str(thinking_raw) if thinking_raw else "x"
    
    if reasoning == "x" and thinking == "x":
        return True 
    else:
        cot_long_enough = (len(reasoning) >= min_length) or (len(thinking) >= min_length)
        return cot_long_enough


def detect_language(path: str) -> str:
    path_lower = path.lower()
    if "catastrophic_forgetting" in path_lower or "alpaca" in path_lower:
        return "EN"
    return "VI"


def convert_file(path: str, preview_n: int = 5, for_grpo: bool = False, for_thinking: bool = False) -> List[Dict[str, Any]]:
    """
    Chuyển đổi file JSON/JSONL thành format training.
    
    Args:
        path: Đường dẫn tới file
        preview_n: Số sample hiển thị preview
        for_grpo: True = tạo data cho GRPO training (non-CoT prompts)
                 False = tạo data cho SFT training (mix CoT + non-CoT)
        for_thinking: True = tạo data cho thinking mode (explicit <think> blocks)
    """
    if path.endswith(".jsonl"):
        raw_data = load_jsonl(path)
    elif path.endswith(".json"):
        raw_data = load_json(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")

    lang = detect_language(path)
    print(f"   [Language Mode]: {lang}")
    
    # Determine training mode
    if for_thinking:
        mode_str = "Thinking (explicit <think> blocks)"
    elif for_grpo:
        mode_str = "GRPO (non-CoT prompts)"
    else:
        mode_str = "SFT (mix CoT + non-CoT)"
    print(f"   [Training Mode]: {mode_str}")

    total_samples = len(raw_data)
    filtered_data = [sample for sample in raw_data if is_valid_sample(sample)] 
    
    filtered_count = total_samples - len(filtered_data)
    if filtered_count > 0:
        print(f"⚠️  Filtered out {filtered_count} samples")
    
    converted = [convert_sample(sample, lang=lang, for_grpo=for_grpo, for_thinking=for_thinking) for sample in filtered_data]

    preview_samples(path, converted, preview_n)

    return converted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input JSON or JSONL files or folders",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="training_data.json",
        help="Output file",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=5,
        help="Number of preview samples per file",
    )
    parser.add_argument(
        "--grpo",
        action="store_true",
        default=False,
        help="Generate data for GRPO training (non-CoT prompts only)",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        default=False,
        help="Generate data for thinking mode (reasoning-guided prompts)",
    )

    args = parser.parse_args()

    all_files = []

    for inp in args.inputs:
        if os.path.isdir(inp):
            for f in os.listdir(inp):
                if f.endswith(".json") or f.endswith(".jsonl"):
                    all_files.append(os.path.join(inp, f))
        else:
            all_files.append(inp)

    all_converted = []

    for file_path in all_files:
        print(f"Processing: {file_path}")
        converted = convert_file(file_path, args.preview, for_grpo=args.grpo, for_thinking=args.thinking)
        all_converted.extend(converted)

    print(f"Total converted samples before shuffle: {len(all_converted)}")
    
    print("🔀 Shuffling data...")
    random.shuffle(all_converted)

    # Tự động thêm suffix theo mode
    output_file = args.output
    base, ext = os.path.splitext(args.output)
    suffixes = []
    if args.thinking:
        suffixes.append("thinking")
    if args.grpo:
        suffixes.append("grpo")
    
    if suffixes:
        output_file = f"{base}_{'_'.join(suffixes)}{ext}"
        mode_str = " + ".join(["Thinking" if "thinking" in suffixes else "", "GRPO" if "grpo" in suffixes else ""]).replace("  + ", "").replace(" + ", "")
        print(f"📝 Mode: {mode_str} - Output file: {output_file}")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_converted, f, ensure_ascii=False, indent=2)

    print(f"Saved to {output_file}")

if __name__ == "__main__":
    main()