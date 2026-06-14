document.addEventListener('DOMContentLoaded', () => {
    // 1. Drag and Drop File Upload
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const fileSelectBtn = document.getElementById('file-select-btn');
    const scannerForm = document.getElementById('scanner-form');
    const loaderOverlay = document.getElementById('loader-overlay');
    
    if (dropZone && fileInput && scannerForm) {
        // Trigger file input click when dropzone or select button is clicked
        if (fileSelectBtn) {
            fileSelectBtn.addEventListener('click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                fileInput.click();
            });
        }
        
        dropZone.addEventListener('click', (e) => {
            // Only click if we didn't click the browse button directly
            if (e.target !== fileSelectBtn) {
                fileInput.click();
            }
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

        // Handle dropped files and auto-submit
        dropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                fileInput.files = files;
                autoSubmitForm();
            }
        });

        // Handle selected files and auto-submit
        fileInput.addEventListener('change', () => {
            if (fileInput.files.length > 0) {
                autoSubmitForm();
            }
        });
    }

    function autoSubmitForm() {
        if (scannerForm && loaderOverlay) {
            // Show loader overlay
            loaderOverlay.classList.remove('hidden');
            loaderOverlay.classList.add('flex');
            // Submit form
            scannerForm.submit();
        }
    }

    // 2. Diagnostic Modal Interactions
    const diagnosticModal = document.getElementById('diagnostic-modal');
    const closeBtn = document.getElementById('modal-close-btn');
    const closeActionBtn = document.getElementById('modal-close-action-btn');

    function closeModal() {
        if (diagnosticModal) {
            diagnosticModal.classList.add('hidden');
            // Remove prediction from URL if any, or reload cleanly to clear predictions
            window.location.href = window.location.pathname;
        }
    }

    if (diagnosticModal) {
        if (closeBtn) closeBtn.addEventListener('click', closeModal);
        if (closeActionBtn) closeActionBtn.addEventListener('click', closeModal);
        
        // Close modal when clicking outside the card
        diagnosticModal.addEventListener('click', (e) => {
            if (e.target === diagnosticModal) {
                closeModal();
            }
        });
    }

    // 3. Grad-CAM Cross-Fade Toggle (Modal view)
    const btnShowOriginal = document.getElementById('btn-show-original');
    const btnShowHeatmap = document.getElementById('btn-show-heatmap');
    const modalMriOriginal = document.getElementById('modal-mri-original');
    const modalMriHeatmap = document.getElementById('modal-mri-heatmap');

    if (btnShowOriginal && btnShowHeatmap && modalMriOriginal && modalMriHeatmap) {
        
        btnShowOriginal.addEventListener('click', () => {
            // Button Styles
            btnShowOriginal.className = "px-3 py-1 text-[10px] font-bold rounded-lg bg-white text-slate-800 shadow-sm transition-all";
            btnShowHeatmap.className = "px-3 py-1 text-[10px] font-bold rounded-lg text-slate-400 hover:text-slate-700 transition-all";
            
            // Image Opacities (Cross-fade)
            modalMriOriginal.classList.replace('opacity-0', 'opacity-100');
            modalMriHeatmap.classList.replace('opacity-100', 'opacity-0');
        });

        btnShowHeatmap.addEventListener('click', () => {
            // Button Styles
            btnShowHeatmap.className = "px-3 py-1 text-[10px] font-bold rounded-lg bg-white text-slate-800 shadow-sm transition-all";
            btnShowOriginal.className = "px-3 py-1 text-[10px] font-bold rounded-lg text-slate-400 hover:text-slate-700 transition-all";
            
            // Image Opacities (Cross-fade)
            modalMriOriginal.classList.replace('opacity-100', 'opacity-0');
            modalMriHeatmap.classList.replace('opacity-0', 'opacity-100');
        });
    }
});
