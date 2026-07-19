#include <fstream>
#include <vector>
#include <cstdint>
#include <iostream>
#include "whisper.h"
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
#include <sys/wait.h>

using namespace std;

int main(int argc, char** argv) {

    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " path-to-audio-file path-to-model" << endl;
        return 1;
    }
    
    string input_path = argv[1];

    std::string model_path;
    if (argc >= 3) {
        model_path = argv[2];
    } else {
        const char * env_path = getenv("WHISPER_MODEL_PATH");
        if (env_path != nullptr) {
            model_path = env_path;
        } else {
            cerr << "No model path given. Specify one or set WHSIPER_MODEL_PATH." << endl;
            return 1;
        }
    }

    string wav_path = "/tmp/transcribe_" + std::to_string(getpid()) + ".wav"; 

    // ffmpeg command to convert to wav from qta
    // security risk, but not terrible; anyone who can inject here could just run it on my shell anyway.
    std::string cmd = "ffmpeg -y -loglevel error -i \"" + input_path + "\" -ar 16000 -ac 1 -c:a pcm_s16le \"" + wav_path + "\"";

    int ret = system(cmd.c_str());

    if (!WIFEXITED(ret) || WEXITSTATUS(ret) != 0) {
        cerr << "Conversion failed." << endl;
        remove(wav_path.c_str());
        return 1;
    }

    // read file and determine that it is, in fact, a WAVE / RIFF type file.

    std::ifstream wav_file(wav_path, std::ifstream::binary);

    if (!wav_file) {
        cerr << "Unable to open file." << endl;
        return 1;
    }

    char outer[12];
    wav_file.read(outer, 12);
    if (wav_file.gcount() < 12) {
        cerr << "File too short for outer header." << endl;
        return 1;
    }

    if (memcmp(outer, "RIFF", 4) != 0 || memcmp(outer+8, "WAVE", 4) != 0) {
        cerr << "File type is not RIFF/WAVE. Unable to proceed." << endl;
        return 1;
    }

    // Now iterate over the RIFF chunks and pull out the format data. 
    // Need to make sure it conforms to whisper's requirements

    std::vector<int16_t> samples;
    uint32_t sample_rate = 0;
    uint16_t numChannels = 0, bitsPerSample = 0;
    bool haveFmt = false, haveData = false;
    
    while (!haveData || !haveFmt) {
        char chunkId[4];
        char sizeBytes[4];

        wav_file.read(chunkId, 4);
        if (wav_file.gcount() < 4) break; // make sure to break if there wasn't enough bytes

        wav_file.read(sizeBytes, 4);
        if (wav_file.gcount() < 4) break;

        uint32_t chunkSize;
        memcpy(&chunkSize, sizeBytes, 4);

        // when we reach the "fmt " chunk...
        if (memcmp(chunkId, "fmt ", 4) == 0) {
            std::vector<char> fmtBuf(chunkSize);
            wav_file.read(fmtBuf.data(), chunkSize);

            uint16_t audioFormat;
            memcpy(&audioFormat, fmtBuf.data(), 2);
            memcpy(&numChannels, fmtBuf.data() + 2, 2);
            memcpy(&sample_rate, fmtBuf.data() + 4, 4);
            memcpy(&bitsPerSample, fmtBuf.data() + 14, 2);

            if (audioFormat != 1 || numChannels != 1 || sample_rate != 16000 || bitsPerSample != 16) {
                cerr << "Bad format. Expected PCM, mono, 16kHz, 16-bit. Try again with a new file!" << endl;
                return 1;
            }

            haveFmt = true;

        // get the data after finding the "data" chunk...
        } else if (memcmp(chunkId, "data", 4) == 0) {
            samples.resize(chunkSize / sizeof(int16_t));
            wav_file.read(reinterpret_cast<char*>(samples.data()), chunkSize);
            if(wav_file.gcount() < chunkSize) {
                cerr << "File appears truncated. Could not read the amount of data that the header claimed to have." << endl;
                return 1; 
            }
            haveData = true;
        } else {
            std::streamoff skip = chunkSize + (chunkSize % 2);
            wav_file.seekg(skip, std::ios::cur);
        }

    }

    if (!haveFmt) {
        cerr << "Never found a fmt chunk in the header. Bad file." << endl;
        return 1;
    }

    if (!haveData) {
        cerr << "Never found a data chunk in the header. Bad file." << endl;
        return 1;
    }

    // now we have the data!
    std::vector<float> pcmf32(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        pcmf32[i] = static_cast<float>(samples[i]) / 32768.0f;
    }
    
    // use the data.
    cerr << pcmf32.size();

    struct whisper_context * ctx = whisper_init_from_file(model_path.c_str());
    if (ctx == nullptr) {
        cerr << "Failed to load model." << endl;
        whisper_free(ctx);
        return 1;
    }

    struct whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    params.language = "auto";
    params.print_progress = false;

    int result = whisper_full(ctx, params, pcmf32.data(), pcmf32.size());
    if (result != 0) {
        cerr << "whisper_full failed with code " << result << "." << endl;
        whisper_free(ctx);
        return 1;
    }

    int n_segments = whisper_full_n_segments(ctx);
    string full_text = "ESP: ";
    for (int i = 0; i < n_segments; ++i) {
        const char * text = whisper_full_get_segment_text(ctx, i);
        full_text += text;
        cout << text << endl;
    }

    whisper_free(ctx);

    // copy the output
    FILE * pipe = popen("LANG=en_US.UTF-8 LC_CTYPE=en_US.UTF-8 pbcopy", "w");
    if (pipe == nullptr) {
        cerr << "Failed to open pbcopy." << endl;
    } else {
        fwrite(full_text.data(), 1, full_text.size(), pipe);
        pclose(pipe);
    }

    remove(wav_path.c_str());
    return 0;

}