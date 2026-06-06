document.addEventListener('DOMContentLoaded', () => {
    // 1. Drag and Drop File Upload
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const fileSelectBtn = document.getElementById('file-select-btn');
    const fileInfo = document.getElementById('file-info');
    const selectedFilename = document.getElementById('selected-filename');
    const uploadPrompt = document.getElementById('upload-prompt');
    const scannerForm = document.getElementById('scanner-form');
    const loaderOverlay = document.getElementById('loader-overlay');
    
    if (dropZone && fileInput) {
        // Trigger file input click
        if (fileSelectBtn) {
            fileSelectBtn.addEventListener('click', (e) => {
                e.preventDefault();
                fileInput.click();
            });
        }
        
        dropZone.addEventListener('click', () => {
            fileInput.click();
        });

        // Highlight drop zone on drag events
        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropZone.classList.add('dragover');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropZone.classList.remove('dragover');
            }, false);
        });

        // Handle dropped files
        dropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                fileInput.files = files;
                updateFileInfo(files[0].name);
            }
        });

        // Handle selected files
        fileInput.addEventListener('change', () => {
            if (fileInput.files.length > 0) {
                updateFileInfo(fileInput.files[0].name);
            }
        });
    }

    function updateFileInfo(name) {
        if (selectedFilename && fileInfo && uploadPrompt) {
            selectedFilename.textContent = name;
            fileInfo.classList.remove('hidden');
            uploadPrompt.classList.add('hidden');
        }
    }

    // 2. Show Loader on Form Submission
    if (scannerForm && loaderOverlay) {
        scannerForm.addEventListener('submit', () => {
            loaderOverlay.classList.remove('hidden');
            loaderOverlay.classList.add('flex');
        });
    }

    // 3. Grad-CAM Comparison View Toggle (Original vs. Overlay)
    const toggleGradcam = document.getElementById('toggle-gradcam');
    const originalImage = document.getElementById('mri-original');
    const heatmapImage = document.getElementById('mri-heatmap');

    if (toggleGradcam && originalImage && heatmapImage) {
        toggleGradcam.addEventListener('change', () => {
            if (toggleGradcam.checked) {
                // Show Heatmap
                originalImage.classList.add('hidden');
                heatmapImage.classList.remove('hidden');
            } else {
                // Show Original
                originalImage.classList.remove('hidden');
                heatmapImage.classList.add('hidden');
            }
        });
    }
});
