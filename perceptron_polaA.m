%% =====================================================================
%  PENGENALAN POLA KARAKTER "A" DENGAN PERCEPTRON
%  Kasus 2 - Mata Kuliah Kecerdasan Buatan Hybrid (Jaringan Syaraf Tiruan)
%  Nama : Ikrar Gempur Tirani
%  NIM  : D121231015
%
%  Tujuan : melatih sebuah perceptron satu-lapis untuk mengenali pola
%           masukan yang menyerupai huruf "A". Terdapat 6 pola masukan
%           berukuran 9x7 (63 unit masukan). Pola 1 & 4 menyerupai "A"
%           (target +1), sisanya bukan "A" (target -1).
%
%  Parameter (sesuai materi, slide "Arsitektur Perceptron"):
%     - bobot awal w = 0, bias b = 0
%     - learning rate alpha = 1
%     - threshold theta = 0,5
%     - fungsi aktivasi tiga nilai: +1, 0, -1
% =====================================================================

clear; clc; close all;

%% 1. Definisi 6 pola masukan (9 baris x 7 kolom)
%  Karakter '#' bernilai +1 (piksel aktif), '.' bernilai -1.
P1 = ['..##...';'...#...';'...#...';'..#.#..';'..#.#..';'.#####.';'.#...#.';'.#...#.';'###.###']; % A
P2 = ['######.';'.#....#';'.#....#';'.#....#';'.#####.';'.#....#';'.#....#';'.#....#';'######.']; % B
P3 = ['..####.';'.#....#';'#......';'#......';'#......';'#......';'#......';'.#....#';'..####.']; % C
P4 = ['...#...';'...#...';'...#...';'..#.#..';'..#.#..';'.#...#.';'.#####.';'.#...#.';'.#...#.']; % A
P5 = ['######.';'#.....#';'#.....#';'#.....#';'######.';'#.....#';'#.....#';'#.....#';'######.']; % B
P6 = ['..###..';'.#...#.';'#.....#';'#......';'#......';'#......';'#.....#';'.#...#.';'..###..']; % C

patterns = {P1, P2, P3, P4, P5, P6};
labels   = {'A(1)','B(1)','C(1)','A(2)','B(2)','C(2)'};
nPat     = numel(patterns);

%% 2. Ubah tiap pola menjadi vektor bipolar 1x63 (dibaca kiri->kanan, atas->bawah)
X = zeros(nPat, 63);
for k = 1:nPat
    Pk   = patterns{k};
    bits = reshape(Pk', 1, 63);      % transpose lalu reshape => urutan baris demi baris
    X(k,:) = (bits == '#') * 2 - 1;  % '#' -> +1, '.' -> -1
end

% Target: +1 untuk pola menyerupai 'A' (pola 1 dan 4), -1 untuk lainnya
t = [1, -1, -1, 1, -1, -1];

%% 3. Inisialisasi parameter perceptron
alpha = 1;        % learning rate
theta = 0.5;      % threshold
w = zeros(1, 63); % bobot awal
b = 0;            % bias awal
maxEpoch = 100;

% Fungsi aktivasi tiga nilai: +1 jika net>theta, -1 jika net<-theta, 0 selainnya
f = @(net) double(net > theta) - double(net < -theta);

%% 4. Proses pelatihan (perceptron learning rule)
fprintf('=== PELATIHAN PERCEPTRON ===\n');
fprintf('Epoch | jumlah update bobot\n');
for epoch = 1:maxEpoch
    updates = 0;
    for k = 1:nPat
        net = X(k,:) * w' + b;     % net = sum(xi*wi) + b
        y   = f(net);
        if y ~= t(k)               % perbaiki hanya bila keluaran salah
            w = w + alpha * t(k) * X(k,:);
            b = b + alpha * t(k);
            updates = updates + 1;
        end
    end
    fprintf('%5d | %d\n', epoch, updates);
    if updates == 0                % kondisi berhenti: tidak ada perubahan bobot
        break;
    end
end
fprintf('Pelatihan konvergen pada epoch ke-%d (bias akhir b = %d)\n', epoch, b);

%% 5. Pengujian terhadap 6 pola pelatihan
fprintf('\n=== PENGUJIAN POLA PELATIHAN ===\n');
benar = 0;
for k = 1:nPat
    net = X(k,:) * w' + b;
    y   = f(net);
    status = 'BENAR';
    if y ~= t(k), status = 'SALAH'; end
    if y == t(k), benar = benar + 1; end
    fprintf('Pola %d (%s): net = %4d | y = %+d | target = %+d | %s\n', ...
        k, labels{k}, net, y, t(k), status);
end
fprintf('Akurasi pelatihan: %d/%d (%.0f%%)\n', benar, nPat, 100*benar/nPat);

%% 6. Uji ketahanan terhadap derau (noise) pada pola "A" (Pola 1)
%  Beberapa piksel dibalik secara acak, lalu diuji apakah masih dikenali 'A'.
fprintf('\n=== UJI KETAHANAN DERAU (Pola 1 = A) ===\n');
rng(0);
trials = 200;
for n = [1 2 3 5 8]
    ok = 0;
    for it = 1:trials
        xx = X(1,:);
        idx = randperm(63, n);     % pilih n piksel acak
        xx(idx) = -xx(idx);        % balik nilainya
        if f(xx * w' + b) == 1, ok = ok + 1; end
    end
    fprintf('  flip %d piksel: dikenali "A" %3d/%d (%.0f%%)\n', n, ok, trials, 100*ok/trials);
end

%% 7. Visualisasi: 6 pola masukan dan peta bobot hasil pelatihan
figure('Name','6 Pola Masukan','Color','w');
for k = 1:nPat
    subplot(2,3,k);
    imagesc(reshape(X(k,:), 7, 9)');   % kembalikan ke matriks 9x7
    colormap(gray); axis image off;
    title(sprintf('Pola %d (%s) t=%+d', k, labels{k}, t(k)));
end

figure('Name','Peta Bobot Akhir','Color','w');
imagesc(reshape(w, 7, 9)');            % bobot dipetakan ke posisi piksel
colormap(jet); colorbar; axis image;
title(sprintf('Peta Bobot Akhir (bias = %d)', b));

% Simpan bobot akhir (opsional, untuk dokumentasi/repo)
save('bobot_perceptron.mat', 'w', 'b', 'theta', 'alpha');
fprintf('\nBobot akhir disimpan ke bobot_perceptron.mat\n');