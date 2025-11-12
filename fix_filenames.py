import os

dataset_dir = 'dataset'
correct_id = '420'  # Change this to your criminal ID

for filename in os.listdir(dataset_dir):
    if ',' in filename:
        new_name = filename.replace(f'{correct_id},421', correct_id)
        os.rename(os.path.join(dataset_dir, filename), os.path.join(dataset_dir, new_name))
        print(f'Renamed: {filename} → {new_name}')
