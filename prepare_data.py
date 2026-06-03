import os
import urllib.request
import urllib.parse
import json
import zipfile
import shutil
from pathlib import Path

def download_and_extract():
    print(">>> НАЧИНАЕМ ПОДГОТОВКУ ДАННЫХ...")
    work_dir = Path(os.getcwd())
    final_images_dir = work_dir / "unpacked_images"
    
    # Защита от повторного скачивания
    if final_images_dir.exists() and any(final_images_dir.iterdir()):
        print("[+] Папка unpacked_images уже существует и не пуста. Пропускаем скачивание.")
        return

    public_link = "https://disk.yandex.ru/d/OZsgLSz_MTNR0A"
    api_url = f"https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key={urllib.parse.quote(public_link)}"
    
    dataset_dir = work_dir / "dataset_download"
    dataset_dir.mkdir(exist_ok=True)
    master_zip = dataset_dir / "master_archive.zip"
    final_images_dir.mkdir(exist_ok=True)

    print("[*] Получаем прямую ссылку через API Яндекса...")
    req = urllib.request.Request(api_url)
    with urllib.request.urlopen(req) as response:
        download_url = json.loads(response.read().decode('utf-8'))['href']
        
    print("[*] Скачиваем 1.18 ГБ данных... (это займет около 15-30 секунд)")
    with urllib.request.urlopen(download_url) as response, open(master_zip, 'wb') as out_file:
        shutil.copyfileobj(response, out_file, length=8*1024*1024) 

    print("[*] Распаковываем архивы...")
    with zipfile.ZipFile(master_zip, 'r') as zip_ref:
        zip_ref.extractall(dataset_dir)
        
    # Ищем все внутренние архивы и распаковываем их в одну папку
    for z_path in dataset_dir.rglob('*.zip'):
        if z_path.name != 'master_archive.zip':
            with zipfile.ZipFile(z_path, 'r') as zip_ref:
                zip_ref.extractall(final_images_dir)
                
    print("[+] ДАННЫЕ УСПЕШНО ЗАГРУЖЕНЫ И ГОТОВЫ ДЛЯ PYTORCH!")

if __name__ == '__main__':
    download_and_extract()