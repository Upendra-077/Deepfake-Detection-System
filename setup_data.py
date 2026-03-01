import os

def create_folders():
    folders = [
        'data/train/real',
        'data/train/fake',
        'data/test/real',
        'data/test/fake',
        'models'
    ]
    for folder in folders:
        path = os.path.join(os.getcwd(), folder)
        if not os.path.exists(path):
            os.makedirs(path)
            print(f"Created: {folder}")
        else:
            print(f"Already exists: {folder}")

if __name__ == "__main__":
    create_folders()