# Digital-Image-Watermarking-Using-DWT-DCT-with-Machine-Learning-Based-Authentication
This project implements a hybrid digital image watermarking system using Discrete Wavelet Transform (DWT) and Discrete Cosine Transform (DCT) combined with a Machine Learning (SVM) classifier for automated copyright verification.


function DWT_DCT_Watermark_GUI_withML
    close all;
    clearvars -global;
    clc;

    % Global storage for images & params
    handles = struct();
    handles.Cover = [];           
    handles.CoverRGB = [];        
    handles.Watermark = [];       
    handles.Watermarked = [];     
    handles.Noisy = [];
    handles.Filtered = [];
    handles.Recovered = [];
    handles.Params.alpha = 0.02;  
    handles.Params.noise_amount = 0.02;
    handles.MLModel = [];        
    handles.MLTrainingInfo = [];  

    % Create figure
    fig = figure('Name','Image Watermarking - DWT + DCT (with ML)','Units','pixels',...
        'Position',[80 80 1230 520],'Color',[0.94 0.94 0.94],'MenuBar','none','NumberTitle','off');

    % Left control panel (buttons)
    leftX = 10; leftW = 170; topY = 480; btnH = 33; gap = 10;
    uipanel('Parent',fig,'Title','Menu','FontWeight','bold','Units','pixels',...
        'Position',[leftX 10 leftW 500],'BackgroundColor',[0.86 0.86 0.86]);

    % Buttons column
    btnY = 450;
    uicontrol('Parent',fig,'Style','pushbutton','String','Select Cover Image',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbSelectCover);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','Select Watermark',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbSelectWatermark);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','Embedding',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbEmbedding);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','Retrieval',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbRetrieval);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','Add Noise',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbAddNoise);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','Filter',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbFilter);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','Train ML',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbTrainML);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','ML Detect',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbMLDetect);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','Clear All',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@cbClearAll);
    btnY = btnY - (btnH + gap);
    uicontrol('Parent',fig,'Style','pushbutton','String','Exit',...
        'FontSize',10,'Position',[20 btnY leftW-40 btnH],...
        'Callback',@(src,ev) close(fig));

    % Status area
    statusX = leftX + leftW + 10;
    statusW = 300; statusH = 110;
    uipanel('Parent',fig,'Title','Status / Parameters','Units','pixels',...
        'Position',[statusX 400 statusW statusH],'BackgroundColor',[0.95 0.95 0.95]);
    handles.txtStatus = uicontrol('Parent',fig,'Style','text','String','Status: Ready',...
        'FontSize',10,'HorizontalAlignment','left','Units','pixels','Position',[statusX+10 460 statusW-20 50]);

    % Noise attack panel
    noiseX = statusX + statusW + 10;
    noiseW = 470;
    uipanel('Parent',fig,'Title','Noise Attack & Filtering','Units','pixels',...
        'Position',[noiseX 400 noiseW 110],'BackgroundColor',[0.95 0.95 0.95]);
    uicontrol('Parent',fig,'Style','text','String','Enter Noise Amount (0 - 0.5):','Units','pixels',...
        'Position',[noiseX+10 470 180 18],'HorizontalAlignment','left');
    handles.editNoise = uicontrol('Parent',fig,'Style','edit','String','0.02','Units','pixels',...
        'Position',[noiseX+200 470 70 22],'Callback',@cbSetNoise);
    uicontrol('Parent',fig,'Style','popupmenu','String',{'Salt & Pepper','Gaussian'},...
        'Units','pixels','Position',[noiseX+280 470 130 22],'Tag','noiseType','Callback',@cbNOiseType);
    uicontrol('Parent',fig,'Style','text','String','Alpha (embedding strength):','Units','pixels',...
        'Position',[noiseX+10 435 150 18],'HorizontalAlignment','left');
    handles.editAlpha = uicontrol('Parent',fig,'Style','edit','String',num2str(handles.Params.alpha),'Units','pixels',...
        'Position',[noiseX+170 435 80 22],'Callback',@cbSetAlpha);

    % Axes for images (display area)
    axStartX = 220; axW = 230; axH = 180; axGap = 20;
    uicontrol('Parent',fig,'Style','text','String','Image Display Bar','FontWeight','bold','Units','pixels',...
        'Position',[axStartX 405 900 18],'HorizontalAlignment','left','BackgroundColor',[0.94 0.94 0.94]);
    handles.axWatermarked = axes('Parent',fig,'Units','pixels','Position',[axStartX 220 axW axH]);
    title(handles.axWatermarked,'Watermarked Image','FontSize',10); axis(handles.axWatermarked,'off');
    handles.axNoisy = axes('Parent',fig,'Units','pixels','Position',[axStartX+axW+axGap 220 axW axH]);
    title(handles.axNoisy,'Noisy Image','FontSize',10); axis(handles.axNoisy,'off');
    handles.axFiltered = axes('Parent',fig,'Units','pixels','Position',[axStartX+2*(axW+axGap) 220 axW axH]);
    title(handles.axFiltered,'Filtered Image','FontSize',10); axis(handles.axFiltered,'off');
    handles.axRecovered = axes('Parent',fig,'Units','pixels','Position',[axStartX+3*(axW+axGap) 260 170 120]);
    title(handles.axRecovered,'Recovered Watermark','FontSize',10); axis(handles.axRecovered,'off');

    % Output parameters area
    outX = axStartX; outY = 10; outW = 900; outH = 180;
    uipanel('Parent',fig,'Title','Output Parameters','Units','pixels',...
        'Position',[outX outY outW outH],'BackgroundColor',[0.96 0.96 0.96]);
    uicontrol('Parent',fig,'Style','text','String','PSNR in dB:','Units','pixels',...
        'Position',[outX+10 outY+120 100 20],'HorizontalAlignment','left');
    handles.txtPSNR = uicontrol('Parent',fig,'Style','text','String','-','Units','pixels',...
        'Position',[outX+120 outY+120 120 20],'HorizontalAlignment','left');
    uicontrol('Parent',fig,'Style','text','String','Correlation Factor:','Units','pixels',...
        'Position',[outX+10 outY+90 120 20],'HorizontalAlignment','left');
    handles.txtCorr = uicontrol('Parent',fig,'Style','text','String','-','Units','pixels',...
        'Position',[outX+140 outY+90 120 20],'HorizontalAlignment','left');
    uicontrol('Parent',fig,'Style','text','String','SSIM (wm rec vs orig):','Units','pixels',...
        'Position',[outX+10 outY+60 140 20],'HorizontalAlignment','left');
    handles.txtSSIM = uicontrol('Parent',fig,'Style','text','String','-','Units','pixels',...
        'Position',[outX+160 outY+60 120 20],'HorizontalAlignment','left');
    uicontrol('Parent',fig,'Style','text','String','ML Prediction:','Units','pixels',...
        'Position',[outX+320 outY+120 120 20],'HorizontalAlignment','left','FontWeight','bold');
    handles.txtMLPred = uicontrol('Parent',fig,'Style','text','String','-','Units','pixels',...
        'Position',[outX+440 outY+120 220 20],'HorizontalAlignment','left','FontSize',10,'ForegroundColor','blue');

    % Show cover and watermark preview small icons
    uicontrol('Parent',fig,'Style','text','String','Preview (Cover / Watermark)','Units','pixels',...
        'Position',[outX+10 outY+120 240 20],'HorizontalAlignment','left','FontWeight','bold');
    handles.axCoverPreview = axes('Parent',fig,'Units','pixels','Position',[outX+10 outY+60 120 80]); axis(handles.axCoverPreview,'off'); title(handles.axCoverPreview,'Cover');
    handles.axWMPreview = axes('Parent',fig,'Units','pixels','Position',[outX+140 outY+60 120 80]); axis(handles.axWMPreview,'off'); title(handles.axWMPreview,'Watermark');

    % Store handles
    guidata(fig,handles);

    % ---------------- Callbacks ----------------

    function cbSelectCover(~,~)
        handles = guidata(fig);
        [fname, fpath] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp;*.tif','Image Files'}, 'Select Cover Image');
        if isequal(fname,0); return; end
        full = fullfile(fpath,fname);
        img = imread(full);
        handles.CoverRGB = img;
        if size(img,3)==3
            imgGray = rgb2gray(img);
        else
            imgGray = img;
        end
        imgGray = im2double(imgGray);
        handles.Cover = imgGray;
        set(handles.txtStatus,'String',['Status: Cover loaded (',fname,')']);
        axes(handles.axCoverPreview); imshow(img); title('Cover');
        handles.Watermarked = []; handles.Noisy = []; handles.Filtered = []; handles.Recovered = [];
        guidata(fig,handles);
        refreshDisplays();
    end

    function cbSelectWatermark(~,~)
        handles = guidata(fig);
        [fname, fpath] = uigetfile({'*.png;*.bmp;*.jpg;*.jpeg;*.tif','Image Files'}, 'Select Watermark Image');
        if isequal(fname,0); return; end
        full = fullfile(fpath,fname);
        wm = imread(full);
        if size(wm,3)==3
            wm = rgb2gray(wm);
        end
        wm = im2double(wm);
        handles.Watermark = wm;
        set(handles.txtStatus,'String',['Status: Watermark loaded (',fname,')']);
        axes(handles.axWMPreview); imshow(wm); title('Watermark');
        handles.Watermarked = []; handles.Noisy = []; handles.Filtered = []; handles.Recovered = [];
        guidata(fig,handles);
        refreshDisplays();
    end

    function cbSetAlpha(~,~)
        handles = guidata(fig);
        val = str2double(get(handles.editAlpha,'String'));
        if isnan(val) || val < 0
            set(handles.txtStatus,'String','Status: Invalid alpha value');
            return;
        end
        handles.Params.alpha = val;
        guidata(fig,handles);
        set(handles.txtStatus,'String',sprintf('Status: Alpha set to %.4f',val));
    end

    function cbSetNoise(~,~)
        handles = guidata(fig);
        val = str2double(get(handles.editNoise,'String'));
        if isnan(val) || val < 0
            set(handles.txtStatus,'String','Status: Invalid noise amount');
            return;
        end
        handles.Params.noise_amount = val;
        guidata(fig,handles);
        set(handles.txtStatus,'String',sprintf('Status: Noise amount set to %.4f',val));
    end

    function cbNOiseType(~,~)
        % noop
    end

    function cbEmbedding(~,~)
        handles = guidata(fig);
        if isempty(handles.Cover) || isempty(handles.Watermark)
            set(handles.txtStatus,'String','Status: Load cover and watermark first');
            return;
        end
        set(handles.txtStatus,'String','Status: Embedding...'); drawnow;
        tic;
        cover = handles.Cover;
        [cA,cH,cV,cD] = dwt2(cover,'haar');
        [mA, nA] = size(cA);
        wm = imresize(handles.Watermark,[mA nA]);
        wm_norm = wm - mean(wm(:));
        wm_norm = wm_norm ./ (max(abs(wm_norm(:))) + eps);
        C = dct2(cA);
        alpha = handles.Params.alpha;
        C_emb = C + alpha*wm_norm;
        cA_emb = idct2(C_emb);
        watermarked = idwt2(cA_emb,cH,cV,cD,'haar');
        watermarked = mat2gray(watermarked);
        handles.Watermarked = im2uint8(watermarked);
        elapsed = toc;
        set(handles.txtStatus,'String',sprintf('Status: Embedding done in %.3f s',elapsed));
        guidata(fig,handles);
        refreshDisplays();
        updateOutputMetrics();
    end

    function cbAddNoise(~,~)
        handles = guidata(fig);
        if isempty(handles.Watermarked)
            set(handles.txtStatus,'String','Status: Generate watermarked image first');
            return;
        end
        noise_amount = handles.Params.noise_amount;
        noiseTypeMenu = findobj(fig,'Tag','noiseType');
        noiseType = noiseTypeMenu.String{noiseTypeMenu.Value};
        wm = handles.Watermarked;
        img = im2double(wm);
        if strcmp(noiseType,'Salt & Pepper')
            noisy = imnoise(img,'salt & pepper',noise_amount);
        else
            noisy = imnoise(img,'gaussian',0,noise_amount);
        end
        handles.Noisy = im2uint8(noisy);
        set(handles.txtStatus,'String','Status: Noise added');
        guidata(fig,handles);
        refreshDisplays();
    end

    function cbFilter(~,~)
        handles = guidata(fig);
        if isempty(handles.Noisy)
            set(handles.txtStatus,'String','Status: No noisy image to filter');
            return;
        end
        noisy = handles.Noisy;
        % Keep color handling minimal — apply on grayscale
        filtered = medfilt2(rgb2grayIfNeeded(noisy), [3 3]);
        filtered = wiener2(filtered,[5 5]);
        handles.Filtered = im2uint8(filtered);
        set(handles.txtStatus,'String','Status: Filtering applied');
        guidata(fig,handles);
        refreshDisplays();
    end

    % --- Improved retrieval with normalization & contrast stretch ---
    function cbRetrieval(~,~)
        handles = guidata(fig);
        if isempty(handles.Cover)
            set(handles.txtStatus,'String','Status: Need original cover for retrieval');
            return;
        end
        if ~isempty(handles.Filtered)
            target = handles.Filtered; usedTag = 'Filtered';
        elseif ~isempty(handles.Noisy)
            target = handles.Noisy; usedTag = 'Noisy';
        elseif ~isempty(handles.Watermarked)
            target = handles.Watermarked; usedTag = 'Watermarked';
        else
            set(handles.txtStatus,'String','Status: No image available to extract from');
            return;
        end
        set(handles.txtStatus,'String',sprintf('Status: Extracting from %s image...',usedTag)); drawnow;
        tic;
        target_d = im2double(rgb2grayIfNeeded(target));
        cover_d = im2double(handles.Cover);
        [cA_t,~,~,~] = dwt2(target_d,'haar');
        [cA_c,~,~,~] = dwt2(cover_d,'haar');
        Ct = dct2(cA_t);
        Cc = dct2(cA_c);
        alpha = handles.Params.alpha;
        wm_est = (Ct - Cc) / (alpha + eps);
        wm_est = wm_est - min(wm_est(:));
        if max(wm_est(:))>0
            wm_est = wm_est ./ max(wm_est(:));
        end
        if ~isempty(handles.Watermark)
            wm_final = imresize(wm_est, size(handles.Watermark));
        else
            wm_final = wm_est;
        end
        wm_final = imadjust(wm_final, stretchlim(wm_final, [0.02 0.98]), []);
        handles.Recovered = im2uint8(wm_final);
        elapsed = toc;
        set(handles.txtStatus,'String',sprintf('Status: Extraction done in %.3f s',elapsed));
        guidata(fig,handles);
        refreshDisplays();
        updateOutputMetrics();
    end

    function cbClearAll(~,~)
        handles = guidata(fig);
        handles.Cover = []; handles.CoverRGB = []; handles.Watermark = []; handles.Watermarked = [];
        handles.Noisy = []; handles.Filtered = []; handles.Recovered = []; handles.MLModel = []; handles.MLTrainingInfo = [];
        set(handles.txtStatus,'String','Status: Cleared.');
        guidata(fig,handles);
        refreshDisplays();
        set(handles.txtPSNR,'String','-'); set(handles.txtCorr,'String','-'); set(handles.txtTime,'String','-'); set(handles.txtSSIM,'String','-'); set(handles.txtMLPred,'String','-');
        cla(handles.axCoverPreview); cla(handles.axWMPreview);
    end

    % ---------------- Machine Learning: Training & Detection ----------------

    % Train ML model on-the-fly using loaded cover & watermark
    function cbTrainML(~,~)
        handles = guidata(fig);
        if isempty(handles.Cover) || isempty(handles.Watermark)
            set(handles.txtStatus,'String','Status: Load cover and watermark before training ML');
            return;
        end
        set(handles.txtStatus,'String','Status: Generating training data and training ML model...'); drawnow;
        tic;
        % Training parameters
        numAlpha = 5; alphas = linspace(0.005, 0.04, numAlpha);
        noiseLevels = [0, 0.01, 0.02, 0.04];
        noiseTypes = {'none','salt','gauss'};
        nPerCombo = 3; % augment with small variations
        X = []; Y = [];
        % Use the single cover image to synthesize training set
        for a = 1:length(alphas)
            alpha_val = alphas(a);
            for nt = 1:length(noiseTypes)
                ntype = noiseTypes{nt};
                for nl = 1:length(noiseLevels)
                    nlev = noiseLevels(nl);
                    for rep = 1:nPerCombo
                        % Create watermarked
                        [cA, cH, cV, cD] = dwt2(handles.Cover,'haar');
                        [mA, nA] = size(cA);
                        wm = imresize(handles.Watermark,[mA nA]);
                        wm_norm = wm - mean(wm(:));
                        wm_norm = wm_norm ./ (max(abs(wm_norm(:))) + eps);
                        C = dct2(cA);
                        C_emb = C + alpha_val*wm_norm;
                        cA_emb = idct2(C_emb);
                        wmarked = idwt2(cA_emb,cH,cV,cD,'haar');
                        wmarked = mat2gray(wmarked);
                        wmarked_u8 = im2uint8(wmarked);
                        % Attack (apply noise)
                        img = im2double(wmarked_u8);
                        switch ntype
                            case 'salt'
                                attacked = imnoise(img,'salt & pepper',nlev);
                            case 'gauss'
                                attacked = imnoise(img,'gaussian',0,nlev);
                            otherwise
                                attacked = img;
                        end
                        attacked_u8 = im2uint8(attacked);
                        % Extract recovered watermark from attacked image (non-blind, using original cover)
                        wm_rec = extract_wm_from(handles.Cover, attacked_u8, handles.Params.alpha); % note: alpha used only in formula; we'll compute features w.r.t true alpha
                        % Compute features
                        feat = compute_features(handles.Cover, wmarked_u8, attacked_u8, wm_rec, handles.Watermark);
                        X = [X; feat];
                        Y = [Y; 1]; % watermarked
                        % Also generate negative sample: cover with similar attack but no watermark
                        cover_attacked = attacked; % create non-watermarked attacked by applying same noise to original cover (so features differ)
                        cover_attacked_u8 = im2uint8(cover_attacked);
                        wm_rec_neg = extract_wm_from(handles.Cover, cover_attacked_u8, handles.Params.alpha);
                        feat_neg = compute_features(handles.Cover, im2uint8(handles.Cover), cover_attacked_u8, wm_rec_neg, handles.Watermark);
                        X = [X; feat_neg];
                        Y = [Y; 0];
                    end
                end
            end
        end
        % Train SVM (standardize features)
        try
            SVMModel = fitcsvm(X,Y,'Standardize',true,'KernelFunction','rbf','KernelScale','auto','ClassNames',[0,1]);
            CVSVMModel = crossval(SVMModel,'KFold',5);
            classLoss = kfoldLoss(CVSVMModel);
            elapsed = toc;
            handles.MLModel = SVMModel;
            handles.MLTrainingInfo = struct('X',X,'Y',Y,'Loss',classLoss,'Alphas',alphas);
            guidata(fig,handles);
            set(handles.txtStatus,'String',sprintf('Status: ML trained (CV loss %.3f) in %.2fs',classLoss,elapsed));
            set(handles.txtMLPred,'String',sprintf('Trained (CV loss %.3f)',classLoss));
        catch ME
            set(handles.txtStatus,'String',['Status: ML training failed: ' ME.message]);
            return;
        end
    end

    function cbMLDetect(~,~)
        handles = guidata(fig);
        if isempty(handles.MLModel)
            set(handles.txtStatus,'String','Status: Train ML before detection');
            return;
        end
        if isempty(handles.Watermarked) && isempty(handles.Noisy) && isempty(handles.Filtered)
            set(handles.txtStatus,'String','Status: No image present to detect (generate or load one)');
            return;
        end
        % Pick the image to test (priority Filtered > Noisy > Watermarked)
        if ~isempty(handles.Filtered)
            testImg = handles.Filtered; usedTag = 'Filtered';
        elseif ~isempty(handles.Noisy)
            testImg = handles.Noisy; usedTag = 'Noisy';
        else
            testImg = handles.Watermarked; usedTag = 'Watermarked';
        end
        set(handles.txtStatus,'String',sprintf('Status: Computing features and running ML detection on %s...',usedTag)); drawnow;
        % Ensure we have a recovered watermark (run retrieval if not)
        if isempty(handles.Recovered)
            cbRetrieval();
            handles = guidata(fig);
        end
        wm_rec = [];
        if ~isempty(handles.Recovered)
            wm_rec = im2double(handles.Recovered);
        else
            wm_rec = extract_wm_from(handles.Cover, testImg, handles.Params.alpha);
        end
        feat = compute_features(handles.Cover, handles.Watermarked, testImg, wm_rec, handles.Watermark);
        % SVM predict (we used numeric labels 0/1)
        [label,score] = predict(handles.MLModel,feat);
        predLabel = label;
        % Score: for binary SVM 'score' second column is the positive-class score usually
        if size(score,2) == 2
            conf = score(2);
        else
            conf = score(1);
        end
        if predLabel==1
            resStr = sprintf('Watermark PRESENT (score %.3f)', conf);
            set(handles.txtMLPred,'String',resStr);
            set(handles.txtMLPred,'ForegroundColor',[0 0.5 0]);
        else
            resStr = sprintf('Watermark ABSENT (score %.3f)', conf);
            set(handles.txtMLPred,'String',resStr);
            set(handles.txtMLPred,'ForegroundColor',[0.6 0 0]);
        end
        set(handles.txtStatus,'String',sprintf('Status: ML detection done (%s)', usedTag));
    end

    % ---------------- Helper functions ----------------

    function feat = compute_features(cover, wmarked_u8, testImg_u8, wm_rec, wm_orig)
        % All inputs are either uint8 or double in 0..1; ensure double [0,1]
        if ~isempty(cover)
            cover_d = im2double(cover);
        else
            cover_d = [];
        end
        if ~isempty(wmarked_u8)
            wmarked_d = im2double(wmarked_u8);
        else
            wmarked_d = [];
        end
        test_d = im2double(testImg_u8);
        wm_rec_d = im2double(wm_rec);
        % Feature 1: PSNR between test image and original cover (if cover present)
        if ~isempty(cover_d)
            try
                psnr_val = psnr(test_d, im2double(im2uint8(cover_d)));
            catch
                psnr_val = 0;
            end
        else
            psnr_val = 0;
        end
        % Feature 2: corr2 between recovered watermark and original watermark (if both exist)
        if ~isempty(wm_orig) && ~isempty(wm_rec_d)
            wm_orig_d = im2double(wm_orig);
            wm_orig_r = imresize(wm_orig_d, size(wm_rec_d));
            corr_val = corr2(wm_orig_r, wm_rec_d);
            try
                ssim_val = ssim(wm_rec_d, wm_orig_r);
            catch
                ssim_val = 0;
            end
        else
            corr_val = 0;
            ssim_val = 0;
        end
        % Feature 4: global energy / mean abs of recovered watermark
        mean_rec = mean(wm_rec_d(:));
        std_rec = std(wm_rec_d(:));
        % Feature 5: histogram-based feature of test image (flattened low-dim)
        h = imhist(im2uint8(test_d));
        h = h / sum(h(:));
        % reduce histogram to few bins (sum groups)
        hbins = [sum(h(1:32)); sum(h(33:64)); sum(h(65:128)); sum(h(129:192)); sum(h(193:256))];
        feat = [psnr_val, corr_val, ssim_val, mean_rec, std_rec, hbins'];
    end

    function wm_rec = extract_wm_from(cover_gray, test_u8, alpha_for_formula)
        % Non-blind extraction (same as retrieval logic)
        test_d = im2double(rgb2grayIfNeeded(test_u8));
        cover_d = im2double(cover_gray);
        [cA_t,~,~,~] = dwt2(test_d,'haar');
        [cA_c,~,~,~] = dwt2(cover_d,'haar');
        Ct = dct2(cA_t);
        Cc = dct2(cA_c);
        wm_est = (Ct - Cc) / (alpha_for_formula + eps);
        wm_est = wm_est - min(wm_est(:));
        if max(wm_est(:))>0
            wm_est = wm_est ./ max(wm_est(:));
        end
        % Resize to watermark size if available (we don't have it here) - return approx
        wm_rec = wm_est;
    end

    % Refresh image displays
    function refreshDisplays()
        handles = guidata(fig);
        axes(handles.axWatermarked); cla(handles.axWatermarked);
        if ~isempty(handles.Watermarked)
            imshow(handles.Watermarked); title('Watermarked Image');
        else
            text(0.1,0.5,'No Image','Parent',handles.axWatermarked,'FontSize',12);
            axis(handles.axWatermarked,'off');
        end
        axes(handles.axNoisy); cla(handles.axNoisy);
        if ~isempty(handles.Noisy)
            imshow(handles.Noisy); title('Noisy Image');
        else
            text(0.1,0.5,'No Image','Parent',handles.axNoisy,'FontSize',12);
            axis(handles.axNoisy,'off');
        end
        axes(handles.axFiltered); cla(handles.axFiltered);
        if ~isempty(handles.Filtered)
            imshow(handles.Filtered); title('Filtered Image');
        else
            text(0.1,0.5,'No Image','Parent',handles.axFiltered,'FontSize',12);
            axis(handles.axFiltered,'off');
        end
        axes(handles.axRecovered); cla(handles.axRecovered);
        if ~isempty(handles.Recovered)
            imshow(handles.Recovered); title('Recovered Watermark');
        else
            text(0.1,0.5,'No Image','Parent',handles.axRecovered,'FontSize',12);
            axis(handles.axRecovered,'off');
        end
    end

    function updateOutputMetrics()
        handles = guidata(fig);
        % PSNR between cover and watermarked
        if ~isempty(handles.Cover) && ~isempty(handles.Watermarked)
            try
                coverUint = im2uint8(handles.Cover);
                psnrVal = psnr(handles.Watermarked, coverUint);
                set(handles.txtPSNR,'String',sprintf('%.4f',psnrVal));
            catch
                set(handles.txtPSNR,'String','-');
            end
        end
        % Correlation between original watermark and recovered
        if ~isempty(handles.Watermark) && ~isempty(handles.Recovered)
            wmOrig = im2double(handles.Watermark);
            wmRec = im2double(handles.Recovered);
            wmOrigR = imresize(wmOrig, size(wmRec));
            c = corr2(wmOrigR, wmRec);
            set(handles.txtCorr,'String',sprintf('%.4f',c));
            try
                s = ssim(wmRec, wmOrigR);
                set(handles.txtSSIM,'String',sprintf('%.4f',s));
            catch
                set(handles.txtSSIM,'String','-');
            end
        end
        guidata(fig,handles);
    end

    function Igray = rgb2grayIfNeeded(I)
        if size(I,3)==3
            Igray = rgb2gray(I);
        else
            Igray = I;
        end
        Igray = im2double(Igray);
    end

end
