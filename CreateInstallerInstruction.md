uv run pyinstaller --noconfirm --onedir --windowed --name Optimization --icon assets/icon.ico --icon assets/icon.ico --add-data "assets/icon.svg:assets" --paths src src/optimization/main.py

После этого открыть installer.iss в Inno Setup, изменить версию и нажать run