import timm

def list_available_models():
    model_names = timm.list_models(pretrained=True)
    return model_names

if __name__ == "__main__":
    models = list_available_models()
    print("Available models:")
    for model in models:
        print(f" - {model}")