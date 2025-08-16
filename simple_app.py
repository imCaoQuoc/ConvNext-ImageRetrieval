"""
Simple Streamlit App for Image Retrieval
Upload an image -> Find similar images
"""

import streamlit as st
import os
import numpy as np
from PIL import Image
import time
import torch

# Import our modules
from image_retrieval import ImageRetrievalSystem
from convnext_model import ConvNextFeatureExtractor

# Page configuration
st.set_page_config(
    page_title="Image Retrieval với ConvNext",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state
if 'retrieval_system' not in st.session_state:
    st.session_state.retrieval_system = None
if 'index_built' not in st.session_state:
    st.session_state.index_built = False

def display_images_in_grid(images, captions=None, n_cols=5):
    """Display images in a grid"""
    n_images = len(images)
    n_rows = (n_images - 1) // n_cols + 1
    
    for row in range(n_rows):
        cols = st.columns(n_cols)
        for col_idx in range(n_cols):
            img_idx = row * n_cols + col_idx
            if img_idx < n_images:
                with cols[col_idx]:
                    if isinstance(images[img_idx], str):
                        img = Image.open(images[img_idx])
                        st.image(img, use_column_width=True)
                    else:
                        st.image(images[img_idx], use_column_width=True)
                    
                    if captions and img_idx < len(captions):
                        st.caption(captions[img_idx])

def main():
    st.title("🔍 Hệ thống tìm kiếm hình ảnh với ConvNext")
    st.markdown("**Upload một hình ảnh → Tìm các hình ảnh tương tự**")
    st.markdown("---")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Cấu hình")
        
        # Data path
        data_path = st.text_input(
            "Đường dẫn thư mục chứa ảnh:",
            value="data/oxbuild_images-v1/",
            help="Nhập đường dẫn đến thư mục chứa các hình ảnh"
        )
        
        # Model selection
        model_name = st.selectbox(
            "Chọn model ConvNext:",
            options=['tiny', 'small', 'base'],
            index=0,
            help="tiny: nhanh nhất, base: chính xác nhất"
        )
        
        # Build index button
        if st.button("🔨 Xây dựng Index", use_container_width=True):
            if os.path.exists(data_path):
                with st.spinner(f"Đang xây dựng index với ConvNext-{model_name}..."):
                    try:
                        # Initialize system
                        st.session_state.retrieval_system = ImageRetrievalSystem(
                            model_name=model_name,
                            index_type='cosine'
                        )
                        
                        # Build index
                        st.session_state.retrieval_system.build_index(
                            data_path=data_path,
                            save_index=True,
                            index_save_path=f"index_{model_name}.pkl"
                        )
                        
                        st.session_state.index_built = True
                        st.success(f"✅ Đã xây dựng index với {len(st.session_state.retrieval_system.image_paths)} hình ảnh!")
                    except Exception as e:
                        st.error(f"❌ Lỗi: {str(e)}")
            else:
                st.error(f"❌ Không tìm thấy thư mục: {data_path}")
        
        # Load existing index
        index_file = f"index_{model_name}.pkl"
        if os.path.exists(index_file):
            if st.button("📂 Load Index có sẵn", use_container_width=True):
                with st.spinner("Đang load index..."):
                    try:
                        st.session_state.retrieval_system = ImageRetrievalSystem(
                            model_name=model_name,
                            index_type='cosine'
                        )
                        st.session_state.retrieval_system.load_index(index_file)
                        st.session_state.index_built = True
                        st.success(f"✅ Đã load index với {len(st.session_state.retrieval_system.image_paths)} hình ảnh!")
                    except Exception as e:
                        st.error(f"❌ Lỗi: {str(e)}")
        
        # Display statistics
        if st.session_state.index_built and st.session_state.retrieval_system:
            st.markdown("---")
            st.subheader("📊 Thống kê")
            stats = st.session_state.retrieval_system.get_statistics()
            st.metric("Số lượng ảnh", stats['total_images'])
            st.metric("Model", stats['model_name'])
            st.metric("Device", stats['device'])
    
    # Main area
    if not st.session_state.index_built:
        st.warning("⚠️ Vui lòng xây dựng hoặc load index từ sidebar trước!")
        
        # Show instructions
        st.markdown("""
        ### 📝 Hướng dẫn sử dụng:
        1. **Bước 1:** Nhập đường dẫn thư mục chứa ảnh ở sidebar
        2. **Bước 2:** Click "Xây dựng Index" để tạo index mới (hoặc "Load Index" nếu đã có)
        3. **Bước 3:** Upload hình ảnh của bạn để tìm kiếm
        4. **Bước 4:** Xem kết quả các hình ảnh tương tự
        """)
        
    else:
        # Main upload and search interface
        st.subheader("📤 Upload hình ảnh của bạn")
        
        # File uploader - PROMINENT POSITION
        uploaded_file = st.file_uploader(
            "Chọn một hình ảnh (JPG, PNG)",
            type=['jpg', 'jpeg', 'png'],
            help="Upload hình ảnh bạn muốn tìm kiếm các hình tương tự"
        )
        
        if uploaded_file is not None:
            # Display uploaded image and search options
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown("### 📷 Hình ảnh của bạn:")
                query_image = Image.open(uploaded_file)
                st.image(query_image, use_column_width=True)
                st.info(f"Tên file: {uploaded_file.name}")
            
            with col2:
                st.markdown("### ⚙️ Tùy chọn tìm kiếm:")
                
                # Number of results slider
                num_results = st.slider(
                    "Số lượng kết quả muốn hiển thị:",
                    min_value=5,
                    max_value=50,
                    value=10,
                    step=5
                )
                
                # Search button - BIG AND PROMINENT
                st.markdown("")  # Add space
                if st.button("🔍 TÌM KIẾM HÌNH ẢNH TƯƠNG TỰ", 
                           use_container_width=True,
                           type="primary"):
                    
                    with st.spinner("Đang tìm kiếm..."):
                        start_time = time.time()
                        
                        try:
                            # Perform search
                            results = st.session_state.retrieval_system.search_similar_images(
                                query_image,
                                k=num_results,
                                exclude_self=True
                            )
                            
                            search_time = time.time() - start_time
                            
                            # Display results
                            st.success(f"✅ Tìm thấy {len(results['paths'])} hình ảnh trong {search_time:.2f} giây!")
                            
                            # Show results
                            st.markdown("---")
                            st.subheader("🎯 Kết quả tìm kiếm:")
                            
                            # Display metrics
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Số kết quả", len(results['paths']))
                            with col2:
                                st.metric("Độ tương đồng cao nhất", f"{results['distances'][0]:.3f}")
                            with col3:
                                st.metric("Thời gian tìm kiếm", f"{search_time:.2f}s")
                            
                            # Display result images
                            st.markdown("### 📸 Các hình ảnh tương tự:")
                            
                            # Prepare captions
                            captions = []
                            for i, (path, score) in enumerate(zip(results['paths'], results['distances'])):
                                filename = os.path.basename(path)
                                caption = f"#{i+1} - {filename[:25]}\nĐộ tương đồng: {score:.3f}"
                                captions.append(caption)
                            
                            # Display in grid
                            display_images_in_grid(results['paths'], captions, n_cols=5)
                            
                        except Exception as e:
                            st.error(f"❌ Lỗi khi tìm kiếm: {str(e)}")
        else:
            # Prompt to upload
            st.info("👆 Vui lòng upload một hình ảnh để bắt đầu tìm kiếm!")
            
            # Show sample from dataset if available
            if st.session_state.retrieval_system and st.session_state.retrieval_system.image_paths:
                st.markdown("---")
                st.subheader("📸 Một số hình ảnh mẫu trong database:")
                
                # Show random samples
                sample_indices = np.random.choice(
                    len(st.session_state.retrieval_system.image_paths),
                    min(10, len(st.session_state.retrieval_system.image_paths)),
                    replace=False
                )
                sample_paths = [st.session_state.retrieval_system.image_paths[i] for i in sample_indices]
                sample_names = [os.path.basename(p) for p in sample_paths]
                
                display_images_in_grid(sample_paths, sample_names, n_cols=5)

if __name__ == "__main__":
    main()