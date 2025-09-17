import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from datasets import Dataset
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
import json
import os

# 确保Hugging Face模型下载使用镜像站，如果你的网络访问Hugging Face Hub较慢
# 可以在运行脚本前在终端执行：export HF_ENDPOINT=https://hf-mirror.com

# 1. 定义模型路径和数据文件路径
MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"
DATA_FILE = "medical_data.json" # 确保这个文件在你运行脚本的目录下

# 2. 加载Tokenizer
print(f"Loading tokenizer for {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# Qwen模型通常没有pad_token，需要手动设置
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    print(f"Set tokenizer.pad_token to tokenizer.eos_token: {tokenizer.pad_token}")

# 3. 配置QLoRA量化参数
# QLoRA的核心是4位量化和双量化
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                 # 启用4位量化
    bnb_4bit_quant_type="nf4",         # 使用NF4量化类型，这是QLoRA推荐的
    bnb_4bit_compute_dtype=torch.bfloat16, # 计算数据类型，推荐bfloat16以获得更好性能和稳定性
    bnb_4bit_use_double_quant=True,    # 启用双量化，进一步节省显存
)

# 4. 加载预训练模型并应用QLoRA量化
print(f"Loading base model {MODEL_NAME} with QLoRA...")
# AutoModelForCausalLM 适用于文本生成任务
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config, # 应用量化配置
    device_map="auto",              # 自动分配模型到可用设备（GPU）
    torch_dtype=torch.bfloat16,     # 确保模型加载时使用bfloat16
    trust_remote_code=True          # 允许加载Hugging Face Hub上的自定义代码
)
# 禁用cache以兼容梯度检查点
model.config.use_cache = False

# 5. 准备模型进行kbit训练（QLoRA）
# 这一步会冻结所有非LoRA层，并为LoRA适配器准备模型
model = prepare_model_for_kbit_training(model)
print("Model prepared for kbit training.")

# 6. 配置LoRA参数
# LoRA的核心参数：r, lora_alpha, target_modules
lora_config = LoraConfig(
    r=64,                       # LoRA秩，越大表示LoRA层参数越多，表达能力越强，但显存占用也越大
    lora_alpha=16,              # LoRA缩放因子，通常设置为r的一半或相同
    target_modules="all-linear", # 目标模块，"all-linear"表示对所有线性层应用LoRA
    lora_dropout=0.1,           # LoRA层的Dropout比率
    bias="none",                # 偏置项的微调策略，"none"表示不微调偏置
    task_type="CAUSAL_LM",      # 任务类型，因果语言模型
)

# 7. 将LoRA适配器添加到模型
model = get_peft_model(model, lora_config)
print("LoRA adapters added to the model.")
model.print_trainable_parameters() # 打印可训练参数量

# 8. 加载并处理数据集
print(f"Loading and processing data from {DATA_FILE}...")
with open(DATA_FILE, 'r', encoding='utf-8') as f:
    raw_data = json.load(f)

# 将原始数据转换为Hugging Face Dataset格式
dataset = Dataset.from_list(raw_data)

# 定义一个函数，将指令微调数据转换为模型可训练的格式
def format_example(example):
    # Qwen1.5-Chat模型的对话模板
    # <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{instruction}\n<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>
    
    # 构造输入文本
    if example.get("input"):
        # 如果有input，则instruction和input拼接
        full_prompt = f"<|im_start|>user\n{example['instruction']}\n{example['input']}<|im_end|>\n<|im_start|>assistant\n"
    else:
        # 如果没有input，则只有instruction
        full_prompt = f"<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n"
    
    # 构造目标文本（模型需要学习生成的部分）
    full_target = f"{example['output']}<|im_end|>"
    
    # 将输入和目标拼接起来，用于tokenizer
    # 在训练时，我们会计算full_target部分的损失
    return {"prompt": full_prompt, "target": full_target, "text": full_prompt + full_target}

# 应用格式化函数
formatted_dataset = dataset.map(format_example)

# Tokenize数据集
def tokenize_function(examples):
    # 将prompt和target拼接起来进行tokenize
    # 模型会看到完整的对话历史，并学习在assistant部分生成正确内容
    tokenized_inputs = tokenizer(
        examples["text"],
        max_length=512, # 最大序列长度，根据你的显存和数据长度调整
        truncation=True,
        padding="max_length", # 填充到max_length
        return_tensors="pt"
    )
    
    # 在因果语言模型中，labels通常就是input_ids，但需要特殊处理
    # 我们只对assistant的输出部分计算损失
    labels = tokenized_inputs["input_ids"].clone()
    
    # 找到prompt部分的结束位置，将这部分label设置为-100，表示不计算损失
    # 这样模型只会在生成assistant的回答时计算损失
    for i, (prompt, target) in enumerate(zip(examples["prompt"], examples["target"])):
        prompt_tokens = tokenizer(prompt, truncation=True, max_length=512)["input_ids"]
        labels[i, :len(prompt_tokens)] = -100 # 将prompt部分的label设置为-100
    
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

# 应用tokenize函数
tokenized_dataset = formatted_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["instruction", "input", "output", "prompt", "target", "text"] # 移除原始列
)

print("\nFirst tokenized example:")
print(tokenized_dataset[0])
print("\nDecoded first tokenized example (input_ids):")
print(tokenizer.decode(tokenized_dataset[0]["input_ids"], skip_special_tokens=False))
print("\nDecoded first tokenized example (labels, -100 will be ignored):")
# 过滤掉-100再解码，看看模型实际学习生成了什么
print(tokenizer.decode([t for t in tokenized_dataset[0]["labels"] if t != -100], skip_special_tokens=False))

print("\nSetup complete. Model and data are ready for training!")

# 9. 定义Data Collator
# DataCollatorForLanguageModeling 会负责将批次中的数据进行填充，并处理labels
# mlm=False 表示我们进行的是因果语言模型（Causal Language Modeling, CLM）训练
# 在CLM中，模型预测序列中的下一个token，而不是像MLM那样预测被mask的token
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 10. 配置训练参数
# TrainingArguments 包含了所有训练相关的配置
training_args = TrainingArguments(
    output_dir="./qwen_medical_finetuned", # 模型和检查点保存的目录
    num_train_epochs=10,                     # 训练的轮数，对于小数据集可以多一些
    per_device_train_batch_size=1,          # 每个GPU的训练批次大小
                                            # 1.8B模型在4位量化后，12G显存通常可以支持batch_size=1
                                            # 如果显存允许，可以尝试2或4
    gradient_accumulation_steps=8,          # 梯度累积步数
                                            # 实际批次大小 = per_device_train_batch_size * gradient_accumulation_steps
                                            # 这里实际批次大小为 1 * 8 = 8
    gradient_checkpointing=True,            # 启用梯度检查点，可以节省大量显存，但会稍微降低训练速度
    optim="paged_adamw_8bit",               # 优化器，QLoRA推荐使用paged_adamw_8bit，进一步节省显存
    learning_rate=2e-5,                     # 学习率
    fp16=False,                             # 不使用FP16，因为我们已经使用了bfloat16
    bf16=True,                              # 启用bfloat16训练
    max_grad_norm=0.3,                      # 梯度裁剪，防止梯度爆炸
    warmup_ratio=0.03,                      # 学习率预热比例
    lr_scheduler_type="cosine",             # 学习率调度器类型
    logging_steps=10,                       # 每隔多少步记录一次日志
    save_steps=50,                          # 每隔多少步保存一次检查点
    evaluation_strategy="no",               # 不进行评估，因为我们没有验证集
    report_to="none",                       # 不上报到任何平台（如wandb），可以设置为"wandb"等
    remove_unused_columns=False,            # 避免移除数据集中的列，因为Trainer可能会用到
)

# 11. 初始化Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# 12. 开始训练
print("\nStarting training...")
trainer.train()

# ... (前面所有的代码保持不变，从 import torch 到 trainer.train()) ...

# 13. 保存微调后的LoRA适配器
output_dir = "./qwen_medical_finetuned/final_checkpoint"
os.makedirs(output_dir, exist_ok=True)
trainer.model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir) # 也保存tokenizer，以防万一

print(f"\nTraining complete! LoRA adapters saved to {output_dir}")

# 14. (新增) 评估模型困惑度
print("\nEvaluating model perplexity on the training set...")

# 重新加载微调后的模型，用于评估和推理
# 注意：这里我们加载的是带有LoRA适配器的模型，而不是合并后的模型
# 因为合并操作会增加显存，而我们只需要在评估时使用LoRA适配器
eval_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
eval_model.config.use_cache = False # 评估时通常也禁用cache，以保持一致性

# 加载LoRA适配器到评估模型
eval_model = PeftModel.from_pretrained(eval_model, output_dir)
eval_model.eval() # 设置为评估模式

total_eval_loss = 0
num_eval_steps = 0

# 创建一个DataLoader来批量处理数据进行评估
from torch.utils.data import DataLoader
eval_dataloader = DataLoader(tokenized_dataset, batch_size=1, collate_fn=data_collator)

with torch.no_grad():
    for step, batch in enumerate(eval_dataloader):
        # 将批次数据移动到GPU
        batch = {k: v.to(eval_model.device) for k, v in batch.items()}
        
        # 前向传播，计算损失
        outputs = eval_model(**batch)
        loss = outputs.loss
        
        total_eval_loss += loss.item()
        num_eval_steps += 1

# 计算平均损失和困惑度
average_eval_loss = total_eval_loss / num_eval_steps
perplexity = torch.exp(torch.tensor(average_eval_loss))

print(f"Average evaluation loss on training set: {average_eval_loss:.4f}")
print(f"Perplexity on training set: {perplexity.item():.2f}")

# 15. (可选) 加载并测试微调后的模型 (与之前相同，只是现在是第15步)
print("\nLoading fine-tuned model for testing...")

# 首先加载原始的量化模型 (基座模型)
# 注意：这里重新加载模型是为了确保测试时模型状态干净，不带训练时的梯度信息
# 并且为了合并LoRA权重，需要加载原始的量化模型。
base_model_for_inference = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
base_model_for_inference.config.use_cache = True # 推理时启用cache

# 然后加载LoRA适配器
finetuned_model = PeftModel.from_pretrained(base_model_for_inference, output_dir)
# 合并LoRA权重到基座模型，并卸载LoRA结构
# 注意：merge_and_unload() 会将模型转换为全精度的模型，可能会占用更多显存
# 如果显存不够，可以跳过这一步，直接使用finetuned_model进行推理 (它会自动应用LoRA权重)
# 但为了部署方便，通常会合并。对于1.8B模型，合并后在12G显存上推理应该没问题。
finetuned_model = finetuned_model.merge_and_unload() 

# 设置为评估模式
finetuned_model.eval()

# 测试
text_to_test = "什么是糖尿病？"
messages = [
    {"role": "user", "content": text_to_test}
]
input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(finetuned_model.device)

print(f"\nTesting with input: '{text_to_test}'")
with torch.no_grad():
    outputs = finetuned_model.generate(
        input_ids,
        max_new_tokens=256, # 生成的最大token数量
        do_sample=True,     # 启用采样生成
        temperature=0.7,    # 采样温度
        top_k=50,           # Top-K采样
        top_p=0.95,         # Top-P采样
        eos_token_id=tokenizer.eos_token_id, # 结束token
        pad_token_id=tokenizer.pad_token_id # 填充token
    )

response = tokenizer.decode(outputs[0][len(input_ids[0]):], skip_special_tokens=True)
print(f"Fine-tuned model response:\n{response}")

# 再次测试一个不在训练集中的医学问题
text_to_test_2 = "青霉素过敏的人可以使用头孢吗？"
messages_2 = [
    {"role": "user", "content": text_to_test_2}
]
input_ids_2 = tokenizer.apply_chat_template(messages_2, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(finetuned_model.device)

print(f"\nTesting with input: '{text_to_test_2}'")
with torch.no_grad():
    outputs_2 = finetuned_model.generate(
        input_ids_2,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )

response_2 = tokenizer.decode(outputs_2[0][len(input_ids_2[0]):], skip_special_tokens=True) # 修正了之前的错误
print(f"Fine-tuned model response:\n{response_2}")