# Firescout 3.0 Detection API

Fire and smoke detection API with anonymization capabilities.

## Documentation

See the [docs/](docs/) directory for detailed documentation.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure the service:
   ```bash
   cp configs/config.example.yaml configs/config.yaml
   # Edit configs/config.yaml with your settings
   ```

3. Run the service:
   ```bash
   python main.py
   ```

## Project Structure

```
├── src/           # Core source code
├── tests/         # Test files
├── scripts/       # Utility scripts
├── configs/       # Configuration files
├── docs/          # Documentation
├── examples/      # Example code
└── model/         # Model files
```