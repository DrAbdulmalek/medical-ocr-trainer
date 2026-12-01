# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

from pathlib import Path
import editdistance
import torch
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def configure_decoder_tokens(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    max_target_length: int = 192,
) -> VisionEncoderDecoderModel:
    """
    ضبط رموز البداية والنهاية والحشو والحد الأقصى لطول النص المولّد
    ليتوافق مع المرمّز العربي والأسطر العربية الطويلة.
    """
    tokenizer = processor.tokenizer
    bos_or_cls = (
        tokenizer.cls_token_id
        if tokenizer.cls_token_id is not None
        else tokenizer.bos_token_id
    )
    eos_or_sep = (
        tokenizer.sep_token_id
        if tokenizer.sep_token_id is not None
        else tokenizer.eos_token_id
    )

    model.config.decoder_start_token_id = bos_or_cls
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = eos_or_sep
    model.config.max_length = max_target_length

    model.generation_config.decoder_start_token_id = bos_or_cls
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = eos_or_sep
    model.generation_config.max_new_tokens = max_target_length
    model.generation_config.max_length = max_target_length
    return model


def compute_cer(predictions: list[str], references: list[str]) -> float:
    """حساب معدل خطأ المحارف (CER)."""
    total_edits = 0
    total_chars = 0

    for pred, ref in zip(predictions, references):
        p = " ".join(pred.strip().split())
        r = " ".join(ref.strip().split())
        if not r:
            continue
        total_edits += editdistance.eval(p, r)
        total_chars += len(r)

    return (total_edits / total_chars) if total_chars > 0 else 1.0


@torch.no_grad()
def evaluate_cer(
    model: VisionEncoderDecoderModel,
    val_loader: DataLoader,
    processor: TrOCRProcessor,
    device: torch.device,
    max_new_tokens: int = 192,
) -> tuple[float, list[tuple[str, str]]]:
    """تقييم النموذج على val_loader مع ضبط الحد الأقصى للتوليد للأسطر الطويلة."""
    model.eval()
    preds: list[str] = []
    refs: list[str] = []
    samples_preview: list[tuple[str, str]] = []

    for batch in val_loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=max_new_tokens,
        )
        decoded_preds = processor.batch_decode(generated_ids, skip_special_tokens=True)

        batch_refs = list(batch["text"])
        preds.extend(decoded_preds)
        refs.extend(batch_refs)

    cer = compute_cer(preds, refs)
    for p, r in zip(preds[:5], refs[:5]):
        samples_preview.append((p.strip(), r.strip()))

    return cer, samples_preview


def train_trocr(
    train_loader: DataLoader,
    val_loader: DataLoader,
    processor: TrOCRProcessor | None = None,
    model_name: str = "RayR1/trocr-base-arabic-handwritten",
    max_target_length: int = 192,
    epochs: int = 5,
    lr: float = 4e-5,
    save_dir: Path = Path("./best_trocr_ar"),
    local_files_only: bool = False,
) -> tuple[VisionEncoderDecoderModel, TrOCRProcessor]:
    """
    تحميل نموذج TrOCR عربي جاهز (من Hugging Face أو مسار محلي) وتدريبه
    مع دعم الأسطر العربية الطويلة عبر max_target_length.
    """
    if max_target_length < 16:
        raise ValueError("max_target_length يجب أن يكون 16 أو أكثر لاستيعاب النصوص.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"التشغيل على: {device} | max_target_length={max_target_length}")

    if processor is None:
        processor = TrOCRProcessor.from_pretrained(
            model_name, local_files_only=local_files_only
        )

    model = VisionEncoderDecoderModel.from_pretrained(
        model_name, local_files_only=local_files_only
    )
    model = configure_decoder_tokens(
        model=model,
        processor=processor,
        max_target_length=max_target_length,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_cer = float("inf")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0

        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            # حماية إضافية في حال كان طول labels في الـ Dataset أكبر من max_target_length
            if labels.shape[1] > max_target_length:
                labels = labels[:, :max_target_length]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        avg_loss = running_loss / max(steps, 1)
        val_cer, preview = evaluate_cer(
            model=model,
            val_loader=val_loader,
            processor=processor,
            device=device,
            max_new_tokens=max_target_length,
        )

        print(
            f"[Epoch {epoch}/{epochs}] "
            f"Train Loss: {avg_loss:.4f} | Val CER: {val_cer:.4f} ({val_cer * 100:.2f}%)"
        )
        for idx, (pred_txt, ref_txt) in enumerate(preview[:2], start=1):
            print(f"   عينة {idx} -> المتوقع: {pred_txt} | الحقيقي: {ref_txt}")

        if val_cer < best_cer:
            best_cer = val_cer
            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            print(f"   ✓ تم حفظ أفضل نموذج (Val CER = {best_cer:.4f}) في: {save_dir}")

    print(f"انتهى التدريب. أفضل Val CER تم تحقيقه: {best_cer:.4f}")
    return model, processor