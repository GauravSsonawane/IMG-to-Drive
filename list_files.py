import os

print("Files in local-llm:")
for root, dirs, files in os.walk('local-llm'):
    for file in files:
        if not file.startswith('.venv'):
            print(os.path.join(root, file))

print("\nFiles in screen-agent:")
for root, dirs, files in os.walk('screen-agent'):
    for file in files:
        if not file.startswith('.venv'):
            print(os.path.join(root, file))