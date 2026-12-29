from pathlib import Path
from ai.detector import detect_ai_image

TEST_DIR = Path(r"D:\ImageGuardML\test_images")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Confusion matrix counters
TP = 0  # AI correctly predicted as AI
TN = 0  # Real correctly predicted as Real
FP = 0  # Real incorrectly predicted as AI
FN = 0  # AI incorrectly predicted as Real

total = 0

for folder in ["AI", "Real"]:

    folder_path = TEST_DIR / folder

    if not folder_path.exists():
        print(f"Folder not found: {folder_path}")
        continue

    actual_class = folder

    for image_path in folder_path.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            result = detect_ai_image(str(image_path))

            prediction = result["prediction"]
            ai_probability = result["ai_probability"]

            total += 1

            if actual_class == "AI":
                if prediction == "AI Generated":
                    TP += 1
                    status = "CORRECT"
                else:
                    FN += 1
                    status = "WRONG"

            else:
                if prediction == "Real":
                    TN += 1
                    status = "CORRECT"
                else:
                    FP += 1
                    status = "WRONG"

            print(
                f"{image_path.name:25} | "
                f"Actual: {actual_class:4} | "
                f"Predicted: {prediction:12} | "
                f"AI Score: {ai_probability:.4f} | "
                f"{status}"
            )

        except Exception as error:
            print(f"Error processing {image_path.name}: {error}")


if total == 0:
    print("No images were evaluated.")
    raise SystemExit

accuracy = (TP + TN) / total * 100

precision = TP / (TP + FP) if (TP + FP) else 0
recall = TP / (TP + FN) if (TP + FN) else 0

f1_score = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

print("\n" + "=" * 55)
print("IMAGEGUARD MODEL EVALUATION REPORT")
print("=" * 55)

print(f"Total Images : {total}")
print(f"Correct      : {TP + TN}")
print(f"Incorrect    : {FP + FN}")

print(f"\nAccuracy  : {accuracy:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1_score * 100:.2f}%")

print("\nCONFUSION MATRIX")
print("-------------------------")
print("                 Predicted")
print("                 AI     Real")
print(f"Actual AI       {TP:4}    {FN:4}")
print(f"Actual Real     {FP:4}    {TN:4}")

print("\nThreshold:", 0.35)
print("=" * 55)