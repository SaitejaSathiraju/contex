import os
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
import re
from datetime import datetime

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import PyPDF2
import pdfplumber
import fitz  # PyMuPDF
from docx import Document
import pandas as pd
import numpy as np
from loguru import logger
from tqdm import tqdm

class LegalRAGSystem:
    """
    Advanced RAG System for Hindi and Telugu Legal Glossaries
    with Government Order pattern recognition
    """
    
    def __init__(self, 
                 data_dir: str = ".",
                 vector_db_path: str = "./vector_db",
                 model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Initialize the Legal RAG System
        
        Args:
            data_dir: Directory containing PDF documents
            vector_db_path: Path for ChromaDB storage
            model_name: Sentence transformer model for embeddings
        """
        self.data_dir = Path(data_dir)
        self.vector_db_path = Path(vector_db_path)
        self.model_name = model_name
        
        # Initialize components
        self.embedding_model = None
        self.chroma_client = None
        self.collections = {}
        
        # Legal language patterns
        self.legal_patterns = {
            'hindi': {
                'formal_openings': [
                    r'सरकारी आदेश',
                    r'अधिसूचना',
                    r'परिपत्र',
                    r'आदेश संख्या',
                    r'दिनांक'
                ],
                'legal_terms': [
                    r'अधिनियम',
                    r'नियम',
                    r'विनियम',
                    r'अधिकार',
                    r'दायित्व',
                    r'कर्तव्य',
                    r'प्रक्रिया',
                    r'प्रावधान'
                ],
                'formal_closings': [
                    r'आदेश दिया जाता है',
                    r'अधिसूचित किया जाता है',
                    r'प्रभावी होगा'
                ]
            },
            'telugu': {
                'formal_openings': [
                    r'ప్రభుత్వ ఉత్తర్వు',
                    r'అధిసూచన',
                    r'పరిపత్ర',
                    r'ఉత్తర్వు సంఖ్య',
                    r'తేదీ'
                ],
                'legal_terms': [
                    r'చట్టం',
                    r'నియమం',
                    r'విధానం',
                    r'అధికారం',
                    r'బాధ్యత',
                    r'కర్తవ్యం',
                    r'ప్రక్రియ',
                    r'ప్రావధానం'
                ],
                'formal_closings': [
                    r'ఉత్తర్వు జారీ చేయబడుతుంది',
                    r'అధిసూచించబడుతుంది',
                    r'ప్రభావం చూపుతుంది'
                ]
            }
        }
        
        # Document metadata
        self.document_metadata = {}
        
        # Setup logging
        self._setup_logging()
        
    def _setup_logging(self):
        """Setup logging configuration"""
        logger.add(
            "legal_rag_{time}.log",
            rotation="10 MB",
            retention="7 days",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"
        )
        
    def initialize(self):
        """Initialize the RAG system components"""
        try:
            logger.info("Initializing Legal RAG System...")
            
            # Initialize embedding model
            logger.info(f"Loading embedding model: {self.model_name}")
            self.embedding_model = SentenceTransformer(self.model_name)
            
            # Initialize ChromaDB
            logger.info("Initializing ChromaDB...")
            self.chroma_client = chromadb.PersistentClient(
                path=str(self.vector_db_path),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Create collections for different document types
            self._create_collections()
            
            logger.info("Legal RAG System initialized successfully!")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG system: {str(e)}")
            raise
            
    def _create_collections(self):
        """Create ChromaDB collections for different document types"""
        collections_config = {
            'hindi_glossary': {
                'description': 'Hindi legal glossary terms and definitions',
                'metadata': {'language': 'hindi', 'type': 'glossary'}
            },
            'telugu_glossary': {
                'description': 'Telugu legal glossary terms and definitions', 
                'metadata': {'language': 'telugu', 'type': 'glossary'}
            },
            'tamil_glossary': {
                'description': 'Tamil legal glossary terms and definitions',
                'metadata': {'language': 'tamil', 'type': 'glossary'}
            },
            'kannada_glossary': {
                'description': 'Kannada legal glossary terms and definitions',
                'metadata': {'language': 'kannada', 'type': 'glossary'}
            },
            'malayalam_glossary': {
                'description': 'Malayalam legal glossary terms and definitions',
                'metadata': {'language': 'malayalam', 'type': 'glossary'}
            },
            'government_orders': {
                'description': 'Government orders and legal documents',
                'metadata': {'type': 'government_order'}
            },
            'legal_patterns': {
                'description': 'Extracted legal language patterns and structures',
                'metadata': {'type': 'pattern'}
            }
        }
        
        for collection_name, config in collections_config.items():
            try:
                collection = self.chroma_client.get_or_create_collection(
                    name=collection_name,
                    metadata=config['metadata']
                )
                self.collections[collection_name] = collection
                logger.info(f"Created/accessed collection: {collection_name}")
            except Exception as e:
                logger.error(f"Failed to create collection {collection_name}: {str(e)}")
                
    def extract_text_from_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract text from PDF using multiple methods for better accuracy
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with extracted text and metadata
        """
        logger.info(f"Extracting text from: {pdf_path}")
        
        text_content = {
            'raw_text': '',
            'pages': [],
            'metadata': {},
            'extraction_method': 'combined'
        }
        
        try:
            # Method 1: PyMuPDF (fitz) - Best for complex layouts
            with fitz.open(pdf_path) as doc:
                text_content['metadata']['total_pages'] = len(doc)
                text_content['metadata']['title'] = doc.metadata.get('title', '')
                text_content['metadata']['author'] = doc.metadata.get('author', '')
                
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    page_text = page.get_text()
                    if page_text.strip():
                        text_content['pages'].append({
                            'page_number': page_num + 1,
                            'text': page_text,
                            'method': 'pymupdf'
                        })
                        text_content['raw_text'] += page_text + '\n'
            
            # Method 2: pdfplumber - Better for tables and structured content
            if not text_content['raw_text'].strip():
                with pdfplumber.open(pdf_path) as pdf:
                    for page_num, page in enumerate(pdf.pages):
                        page_text = page.extract_text()
                        if page_text and page_text.strip():
                            text_content['pages'].append({
                                'page_number': page_num + 1,
                                'text': page_text,
                                'method': 'pdfplumber'
                            })
                            text_content['raw_text'] += page_text + '\n'
            
            # Method 3: PyPDF2 - Fallback method
            if not text_content['raw_text'].strip():
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text_content['metadata']['total_pages'] = len(pdf_reader.pages)
                    
                    for page_num, page in enumerate(pdf_reader.pages):
                        page_text = page.extract_text()
                        if page_text and page_text.strip():
                            text_content['pages'].append({
                                'page_number': page_num + 1,
                                'text': page_text,
                                'method': 'pypdf2'
                            })
                            text_content['raw_text'] += page_text + '\n'
            
            logger.info(f"Successfully extracted text from {pdf_path}")
            return text_content
            
        except Exception as e:
            logger.error(f"Failed to extract text from {pdf_path}: {str(e)}")
            return text_content
            
    def extract_legal_patterns(self, text: str, language: str) -> Dict[str, List[str]]:
        """
        Extract legal language patterns from text
        
        Args:
            text: Input text
            language: Language code ('hindi' or 'telugu')
            
        Returns:
            Dictionary of extracted patterns
        """
        patterns = {
            'formal_openings': [],
            'legal_terms': [],
            'formal_closings': [],
            'document_structure': [],
            'legal_phrases': []
        }
        
        if language not in self.legal_patterns:
            logger.warning(f"Language {language} not supported for pattern extraction")
            return patterns
            
        language_patterns = self.legal_patterns[language]
        
        # Extract patterns using regex
        for pattern_type, regex_patterns in language_patterns.items():
            for pattern in regex_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                patterns[pattern_type].extend(matches)
        
        # Extract document structure patterns
        structure_patterns = [
            r'^\s*\d+\.\s*',  # Numbered lists
            r'^\s*[A-Z][a-z]+\s*:',  # Section headers
            r'^\s*\([a-z]\)\s*',  # Sub-sections
            r'^\s*[IVX]+\.\s*',  # Roman numerals
        ]
        
        for pattern in structure_patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            patterns['document_structure'].extend(matches)
        
        # Extract legal phrases (longer patterns)
        legal_phrase_patterns = [
            r'[^।।]*?(?:अधिनियम|चट्ट|नियम|विनियम)[^।।]*?।',
            r'[^।।]*?(?:कर्तव्य|दायित्व|अधिकार)[^।।]*?।',
            r'[^।।]*?(?:प्रक्रिया|प्रावधान)[^।।]*?।'
        ] if language == 'hindi' else [
            r'[^।।]*?(?:చట్టం|నియమం|విధానం)[^।।]*?।',
            r'[^।।]*?(?:కర్తవ్యం|బాధ్యత|అధికారం)[^।।]*?।',
            r'[^।।]*?(?:ప్రక్రియ|ప్రావధానం)[^।।]*?।'
        ]
        
        for pattern in legal_phrase_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            patterns['legal_phrases'].extend(matches)
        
        return patterns
        
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks for better retrieval
        
        Args:
            text: Input text
            chunk_size: Size of each chunk
            overlap: Overlap between chunks
            
        Returns:
            List of text chunks with metadata
        """
        chunks = []
        words = text.split()
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            if chunk_text.strip():
                chunks.append({
                    'text': chunk_text,
                    'chunk_index': len(chunks),
                    'start_word': i,
                    'end_word': min(i + chunk_size, len(words)),
                    'word_count': len(chunk_words)
                })
        
        return chunks
        
    def process_glossary_documents(self, glossary_dir: str, language: str):
        """
        Process glossary documents and add to vector database
        
        Args:
            glossary_dir: Directory containing glossary PDFs
            language: Language code ('hindi' or 'telugu')
        """
        glossary_path = Path(glossary_dir)
        if not glossary_path.exists():
            logger.error(f"Glossary directory not found: {glossary_dir}")
            return
            
        collection_name = f"{language}_glossary"
        if collection_name not in self.collections:
            logger.error(f"Collection {collection_name} not found")
            return
            
        collection = self.collections[collection_name]
        
        # Process all PDF files in the directory
        pdf_files = list(glossary_path.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDF files in {glossary_dir}")
        
        for pdf_file in tqdm(pdf_files, desc=f"Processing {language} glossaries"):
            try:
                # Extract text
                text_content = self.extract_text_from_pdf(pdf_file)
                
                if not text_content['raw_text'].strip():
                    logger.warning(f"No text extracted from {pdf_file}")
                    continue
                
                # Extract legal patterns
                patterns = self.extract_legal_patterns(text_content['raw_text'], language)
                
                # Chunk the text
                chunks = self.chunk_text(text_content['raw_text'])
                
                # Add chunks to vector database
                for chunk in chunks:
                    # Create embeddings
                    embedding = self.embedding_model.encode(chunk['text']).tolist()
                    
                    # Prepare metadata
                    metadata = {
                        'source_file': str(pdf_file),
                        'language': language,
                        'type': 'glossary',
                        'chunk_index': chunk['chunk_index'],
                        'word_count': chunk['word_count'],
                        'extraction_method': text_content['extraction_method'],
                        'patterns_found': len(patterns['legal_terms']),
                        'document_title': text_content['metadata'].get('title', ''),
                        'total_pages': text_content['metadata'].get('total_pages', 0)
                    }
                    
                    # Add to collection
                    collection.add(
                        embeddings=[embedding],
                        documents=[chunk['text']],
                        metadatas=[metadata],
                        ids=[f"{pdf_file.stem}_{chunk['chunk_index']}"]
                    )
                
                # Store document metadata
                self.document_metadata[str(pdf_file)] = {
                    'language': language,
                    'type': 'glossary',
                    'patterns': patterns,
                    'chunks_count': len(chunks),
                    'processed_at': datetime.now().isoformat()
                }
                
                logger.info(f"Successfully processed {pdf_file} - {len(chunks)} chunks added")
                
            except Exception as e:
                logger.error(f"Failed to process {pdf_file}: {str(e)}")
                
    def process_government_orders(self, go_dir: str):
        """
        Process Government Orders and extract legal patterns
        
        Args:
            go_dir: Directory containing Government Order PDFs
        """
        go_path = Path(go_dir)
        if not go_path.exists():
            logger.error(f"Government Orders directory not found: {go_dir}")
            return
            
        collection = self.collections['government_orders']
        
        # Process all PDF files
        pdf_files = list(go_path.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} Government Order files")
        
        for pdf_file in tqdm(pdf_files, desc="Processing Government Orders"):
            try:
                # Extract text
                text_content = self.extract_text_from_pdf(pdf_file)
                
                if not text_content['raw_text'].strip():
                    logger.warning(f"No text extracted from {pdf_file}")
                    continue
                
                # Extract patterns for both languages
                hindi_patterns = self.extract_legal_patterns(text_content['raw_text'], 'hindi')
                telugu_patterns = self.extract_legal_patterns(text_content['raw_text'], 'telugu')
                
                # Chunk the text
                chunks = self.chunk_text(text_content['raw_text'])
                
                # Add chunks to vector database
                for chunk in chunks:
                    # Create embeddings
                    embedding = self.embedding_model.encode(chunk['text']).tolist()
                    
                    # Prepare metadata
                    metadata = {
                        'source_file': str(pdf_file),
                        'type': 'government_order',
                        'chunk_index': chunk['chunk_index'],
                        'word_count': chunk['word_count'],
                        'hindi_patterns_count': len(hindi_patterns['legal_terms']),
                        'telugu_patterns_count': len(telugu_patterns['legal_terms']),
                        'document_title': text_content['metadata'].get('title', ''),
                        'total_pages': text_content['metadata'].get('total_pages', 0)
                    }
                    
                    # Add to collection
                    collection.add(
                        embeddings=[embedding],
                        documents=[chunk['text']],
                        metadatas=[metadata],
                        ids=[f"{pdf_file.stem}_{chunk['chunk_index']}"]
                    )
                
                # Store patterns separately
                self._store_legal_patterns(pdf_file, hindi_patterns, telugu_patterns)
                
                logger.info(f"Successfully processed {pdf_file} - {len(chunks)} chunks added")
                
            except Exception as e:
                logger.error(f"Failed to process {pdf_file}: {str(e)}")
                
    def _store_legal_patterns(self, source_file: Path, hindi_patterns: Dict, telugu_patterns: Dict):
        """Store extracted legal patterns in the patterns collection"""
        collection = self.collections['legal_patterns']
        
        # Store Hindi patterns
        for pattern_type, patterns in hindi_patterns.items():
            for pattern in patterns:
                if pattern.strip():
                    embedding = self.embedding_model.encode(pattern).tolist()
                    
                    collection.add(
                        embeddings=[embedding],
                        documents=[pattern],
                        metadatas=[{
                            'source_file': str(source_file),
                            'language': 'hindi',
                            'pattern_type': pattern_type,
                            'type': 'pattern'
                        }],
                        ids=[f"hindi_{pattern_type}_{hash(pattern)}"]
                    )
        
        # Store Telugu patterns
        for pattern_type, patterns in telugu_patterns.items():
            for pattern in patterns:
                if pattern.strip():
                    embedding = self.embedding_model.encode(pattern).tolist()
                    
                    collection.add(
                        embeddings=[embedding],
                        documents=[pattern],
                        metadatas=[{
                            'source_file': str(source_file),
                            'language': 'telugu',
                            'pattern_type': pattern_type,
                            'type': 'pattern'
                        }],
                        ids=[f"telugu_{pattern_type}_{hash(pattern)}"]
                    )
                    
    def search_similar_content(self, query: str, language: str, 
                             collection_type: str = 'glossary',
                             top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar content using semantic similarity
        
        Args:
            query: Search query
            language: Language code
            collection_type: Type of collection to search
            top_k: Number of results to return
            
        Returns:
            List of similar documents with scores
        """
        # Map language codes to collection names
        language_mapping = {
            'hi': 'hindi_glossary',
            'te': 'telugu_glossary',
            'ta': 'tamil_glossary',
            'kn': 'kannada_glossary',
            'ml': 'malayalam_glossary',
            'en': 'telugu_glossary'  # For English, use Telugu glossary as it contains English-Telugu translations
        }
        
        if collection_type == 'glossary':
            collection_name = language_mapping.get(language, f"{language}_glossary")
        else:
            collection_name = collection_type
        
        if collection_name not in self.collections:
            logger.error(f"Collection {collection_name} not found")
            return []
            
        collection = self.collections[collection_name]
        
        # Create query embedding
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Search for similar content
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results['documents'][0])):
            formatted_results.append({
                'document': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'similarity_score': 1 - results['distances'][0][i],  # Convert distance to similarity
                'distance': results['distances'][0][i]
            })
        
        return formatted_results
        
    def get_legal_context(self, query: str, language: str) -> Dict[str, Any]:
        """
        Get comprehensive legal context for a query
        
        Args:
            query: Input query
            language: Language code
            
        Returns:
            Dictionary with legal context information
        """
        context = {
            'glossary_matches': [],
            'pattern_matches': [],
            'government_order_matches': [],
            'legal_terms': [],
            'recommended_translations': []
        }
        
        # Search glossary
        glossary_results = self.search_similar_content(query, language, 'glossary', top_k=3)
        context['glossary_matches'] = glossary_results
        
        # Search patterns
        pattern_results = self.search_similar_content(query, language, 'legal_patterns', top_k=5)
        context['pattern_matches'] = pattern_results
        
        # Search government orders
        go_results = self.search_similar_content(query, language, 'government_orders', top_k=3)
        context['government_order_matches'] = go_results
        
        # Extract legal terms from results
        all_documents = []
        for result in glossary_results + pattern_results + go_results:
            all_documents.append(result['document'])
        
        # Find legal terms in the context
        combined_text = ' '.join(all_documents)
        patterns = self.extract_legal_patterns(combined_text, language)
        context['legal_terms'] = patterns['legal_terms']
        
        return context
    
    def split_text_into_chunks(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """
        Split text into overlapping chunks for better processing
        
        Args:
            text: Input text to split
            chunk_size: Maximum size of each chunk
            overlap: Number of characters to overlap between chunks
            
        Returns:
            List of text chunks
        """
        if not text or len(text) <= chunk_size:
            return [text] if text else []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # If this is not the last chunk, try to break at a sentence boundary
            if end < len(text):
                # Look for sentence endings near the end
                for i in range(end, max(start + chunk_size // 2, end - 100), -1):
                    if i < len(text) and text[i] in '.!?।':
                        end = i + 1
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - overlap
            if start >= len(text):
                break
        
        return chunks
    
    def process_glossary_documents_limited(self, glossary_dir: str, language: str, limit: int = 3):
        """
        Process limited number of glossary documents for faster startup
        
        Args:
            glossary_dir: Directory containing glossary PDFs
            language: Language code ('hindi' or 'telugu')
            limit: Maximum number of files to process
        """
        glossary_path = Path(glossary_dir)
        if not glossary_path.exists():
            logger.error(f"Glossary directory not found: {glossary_dir}")
            return
            
        collection_name = f"{language}_glossary"
        if collection_name not in self.collections:
            logger.error(f"Collection {collection_name} not found")
            return
            
        collection = self.collections[collection_name]
        
        # Process limited number of PDF files
        pdf_files = list(glossary_path.glob("*.pdf"))[:limit]
        logger.info(f"Processing first {len(pdf_files)} PDF files from {glossary_dir}")
        
        for pdf_file in tqdm(pdf_files, desc=f"Processing {language} glossaries (limited)"):
            try:
                # Extract text
                text_content = self.extract_text_from_pdf(pdf_file)
                
                if text_content['raw_text']:
                    # Split text into chunks
                    chunks = self.split_text_into_chunks(text_content['raw_text'])
                    
                    # Add chunks to collection
                    for i, chunk in enumerate(chunks):
                        if chunk.strip():
                            embedding = self.embedding_model.encode(chunk).tolist()
                            
                            collection.add(
                                embeddings=[embedding],
                                documents=[chunk],
                                metadatas=[{
                                    'source_file': str(pdf_file),
                                    'language': language,
                                    'type': 'glossary',
                                    'chunk_id': i
                                }],
                                ids=[f"{language}_{pdf_file.stem}_{i}"]
                            )
                    
                    # Store metadata
                    self.document_metadata[str(pdf_file)] = {
                        'type': 'glossary',
                        'language': language,
                        'chunks': len(chunks),
                        'extraction_method': text_content['extraction_method']
                    }
                    
                    logger.info(f"Added {len(chunks)} chunks from {pdf_file.name}")
                else:
                    logger.warning(f"No text extracted from {pdf_file.name}")
                    
            except Exception as e:
                logger.error(f"Failed to process {pdf_file}: {str(e)}")
                continue
    
    def process_government_orders_limited(self, go_dir: str, limit: int = 3):
        """
        Process limited number of government orders for faster startup
        
        Args:
            go_dir: Directory containing government order PDFs
            limit: Maximum number of files to process
        """
        go_path = Path(go_dir)
        if not go_path.exists():
            logger.error(f"Government orders directory not found: {go_dir}")
            return
            
        if 'government_orders' not in self.collections:
            logger.error("Government orders collection not found")
            return
            
        collection = self.collections['government_orders']
        
        # Process limited number of PDF files
        pdf_files = list(go_path.glob("*.pdf"))[:limit]
        logger.info(f"Processing first {len(pdf_files)} government order files from {go_dir}")
        
        for pdf_file in tqdm(pdf_files, desc="Processing government orders (limited)"):
            try:
                # Extract text
                text_content = self.extract_text_from_pdf(pdf_file)
                
                if text_content['raw_text']:
                    # Split text into chunks
                    chunks = self.split_text_into_chunks(text_content['raw_text'])
                    
                    # Add chunks to collection
                    for i, chunk in enumerate(chunks):
                        if chunk.strip():
                            embedding = self.embedding_model.encode(chunk).tolist()
                            
                            collection.add(
                                embeddings=[embedding],
                                documents=[chunk],
                                metadatas=[{
                                    'source_file': str(pdf_file),
                                    'type': 'government_order',
                                    'chunk_id': i
                                }],
                                ids=[f"go_{pdf_file.stem}_{i}"]
                            )
                    
                    # Store metadata
                    self.document_metadata[str(pdf_file)] = {
                        'type': 'government_order',
                        'chunks': len(chunks),
                        'extraction_method': text_content['extraction_method']
                    }
                    
                    logger.info(f"Added {len(chunks)} chunks from {pdf_file.name}")
                else:
                    logger.warning(f"No text extracted from {pdf_file.name}")
                    
            except Exception as e:
                logger.error(f"Failed to process {pdf_file}: {str(e)}")
                continue
    
    def save_metadata(self, output_path: str = "legal_rag_metadata.json"):
        """Save document metadata to file"""
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(self.document_metadata, f, ensure_ascii=False, indent=2)
            logger.info(f"Metadata saved to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save metadata: {str(e)}")
            
    def load_metadata(self, input_path: str = "legal_rag_metadata.json"):
        """Load document metadata from file"""
        try:
            if Path(input_path).exists():
                with open(input_path, 'r', encoding='utf-8') as f:
                    self.document_metadata = json.load(f)
                logger.info(f"Metadata loaded from {input_path}")
            else:
                logger.warning(f"Metadata file not found: {input_path}")
        except Exception as e:
            logger.error(f"Failed to load metadata: {str(e)}")

def main():
    """Main function to demonstrate the Legal RAG System"""
    # Initialize the system
    rag_system = LegalRAGSystem(
        data_dir=".",
        vector_db_path="./vector_db"
    )
    
    try:
        # Initialize components
        rag_system.initialize()
        
        # Process Hindi glossaries
        hindi_glossary_dir = "glossary - hindi"
        if Path(hindi_glossary_dir).exists():
            logger.info("Processing Hindi glossaries...")
            rag_system.process_glossary_documents(hindi_glossary_dir, 'hindi')
        
        # Process Telugu glossaries
        telugu_glossary_dir = "glossary telugu"
        if Path(telugu_glossary_dir).exists():
            logger.info("Processing Telugu glossaries...")
            rag_system.process_glossary_documents(telugu_glossary_dir, 'telugu')
        
        # Process Government Orders
        go_dir = "GOs (1)"
        if Path(go_dir).exists():
            logger.info("Processing Government Orders...")
            rag_system.process_government_orders(go_dir)
        
        # Save metadata
        rag_system.save_metadata()
        
        logger.info("Legal RAG System setup completed successfully!")
        
        # Example search
        query = "अधिनियम"
        context = rag_system.get_legal_context(query, 'hindi')
        logger.info(f"Legal context for '{query}': {len(context['glossary_matches'])} matches found")
        
    except Exception as e:
        logger.error(f"Failed to setup Legal RAG System: {str(e)}")
        raise

if __name__ == "__main__":
    main()

