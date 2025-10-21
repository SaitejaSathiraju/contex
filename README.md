# Legal RAG Translation System

A comprehensive AI-powered translation system specifically designed for Hindi and Telugu legal documents, incorporating advanced RAG (Retrieval-Augmented Generation) technology with legal context awareness.

## 🌟 Features

- **Legal Context Awareness**: Uses RAG system to provide context from Hindi and Telugu legal glossaries
- **Government Order Pattern Recognition**: Analyzes legal language patterns from Government Orders
- **Multi-language Support**: Hindi, Telugu, English, and 20+ other languages
- **Advanced Translation Quality**: Professional, Academic, Casual, and Technical translation modes
- **Real-time Legal Context**: Shows relevant legal terms, patterns, and document matches
- **Document Processing**: Supports PDF, DOC, DOCX, and TXT files
- **Vector Database**: ChromaDB for efficient semantic search
- **Modern UI**: Beautiful, responsive interface with legal theme

## 🚀 Quick Start

### Prerequisites

1. **Python 3.8+** installed
2. **Ollama** installed and running
3. **Git** (optional, for cloning)

### Installation

1. **Run the setup script:**
   ```bash
   python setup.py
   ```

2. **Start the system:**
   - Windows: Double-click `start_system.bat`
   - Linux/Mac: Run `./start_system.sh`

3. **Open your browser:**
   Navigate to `http://localhost:3000/legal_rag_frontend.html`

### Manual Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start Ollama:**
   ```bash
   ollama serve
   ```

3. **Download models:**
   ```bash
   ollama pull llama3.1:8b
   ollama pull gemma2:2b
   ```

4. **Start RAG API:**
   ```bash
   python legal_rag_api.py
   ```

5. **Start web server:**
   ```bash
   python -m http.server 3000
   ```

## 📁 Project Structure

```
legal-rag-system/
├── legal_rag_system.py      # Core RAG system
├── legal_rag_api.py         # FastAPI backend
├── legal_rag_frontend.html  # Enhanced frontend
├── legal_rag_frontend.js    # Frontend JavaScript
├── legal_rag_styles.css     # Enhanced styles
├── requirements.txt         # Python dependencies
├── setup.py                # Setup script
├── start_system.bat        # Windows startup
├── start_system.sh         # Unix startup
├── vector_db/              # ChromaDB storage
├── uploads/                # Document uploads
├── logs/                   # System logs
└── data/                   # Processed data
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with:

```env
RAG_API_URL=http://localhost:8000
OLLAMA_URL=http://localhost:11434
VECTOR_DB_PATH=./vector_db
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

### Legal Pattern Recognition

The system automatically recognizes legal language patterns:

- **Hindi**: अधिनियम, नियम, विनियम, अधिकार, दायित्व, कर्तव्य
- **Telugu**: చట్టం, నియమం, విధానం, అధికారం, బాధ్యత, కర్తవ్యం

## 📚 Usage

### Basic Translation

1. Select source and target languages
2. Enter text or upload a document
3. Enable "Use Legal Context" for enhanced accuracy
4. Click "Translate with Legal Context"

### Legal Context Search

1. Enter text in the source area
2. Click "Search Legal Context"
3. View glossary matches, legal patterns, and government orders

### Document Processing

The system automatically processes:
- Hindi glossaries from `glossary - hindi/`
- Telugu glossaries from `glossary telugu/`
- Government Orders from `GOs (1)/`

## 🎯 Advanced Features

### RAG System Management

- **Setup RAG System**: Process all documents and create vector database
- **Check Status**: View system status and document counts
- **View Collections**: See available document collections

### Translation Quality Levels

- **Professional**: Business and formal document translation
- **Academic**: Scholarly and research document translation
- **Casual**: Informal and conversational translation
- **Technical**: Technical and specialized content translation

### Legal Context Display

- **Glossary Matches**: Similar terms from legal glossaries
- **Legal Patterns**: Recognized legal language patterns
- **Government Orders**: Relevant government order excerpts
- **Legal Terms**: Extracted legal terminology

## 🔍 API Endpoints

### RAG API (Port 8000)

- `GET /status` - System status
- `POST /setup` - Setup RAG system
- `POST /translate` - Translate with legal context
- `POST /search` - Search documents
- `POST /legal-context` - Get legal context
- `GET /collections` - View collections

### Ollama API (Port 11434)

- Standard Ollama API for model inference

## 🛠️ Troubleshooting

### Common Issues

1. **Ollama not running:**
   ```bash
   ollama serve
   ```

2. **RAG system not initialized:**
   - Click "Setup RAG System" in the interface
   - Or run: `python legal_rag_system.py`

3. **Models not found:**
   ```bash
   ollama pull llama3.1:8b
   ```

4. **Port conflicts:**
   - Change ports in `.env` file
   - Update frontend configuration

### Performance Optimization

1. **Use smaller models** for faster processing
2. **Reduce chunk size** for better accuracy
3. **Enable caching** for repeated queries
4. **Use SSD storage** for vector database

## 📊 System Requirements

### Minimum Requirements

- **CPU**: 4 cores, 2.5GHz
- **RAM**: 8GB
- **Storage**: 10GB free space
- **OS**: Windows 10+, macOS 10.15+, Ubuntu 18.04+

### Recommended Requirements

- **CPU**: 8 cores, 3.0GHz
- **RAM**: 16GB
- **Storage**: 50GB SSD
- **GPU**: NVIDIA RTX 3060+ (optional)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details

## 🆘 Support

For issues and questions:

1. Check the troubleshooting section
2. Review system logs in `logs/` directory
3. Check browser console for errors
4. Verify all services are running

## 🔄 Updates

To update the system:

1. Pull latest changes
2. Run `pip install -r requirements.txt`
3. Restart all services
4. Re-run RAG system setup if needed

---

**Note**: This system requires Ollama to be running locally. The quality of translations depends on the AI model used, the legal context available, and the complexity of the source text.
