#include <iostream>

class Buffer {
    private:
    int* arr;
    size_t size_;

    public:
        Buffer(size_t size) : size_(size), arr(new int[size]){
            for(size_t i = 0; i< size_; ++i)
            arr[i] = 0;
        }

        ~Buffer(){
            delete[] arr;
        }

        int sum(const Buffer& buf){
            free(buf.arr)
        }


};

int main(){

}