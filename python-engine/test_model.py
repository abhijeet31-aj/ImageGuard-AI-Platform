from ai.detector import detect_ai_image

images = {
    "REAL IMAGE": r"D:\ImageGuardML\test_images\real.jpg",
    "AI GENERATED IMAGE": r"D:\ImageGuardML\test_images\ai-generated.png"
}

for name, image_path in images.items():
    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    result = detect_ai_image(image_path)

    print("Prediction:", result["prediction"])
    print("AI Probability:", result["ai_probability"])
    print("Confidence:", result["confidence"])
    print("Threshold:", result["threshold"])